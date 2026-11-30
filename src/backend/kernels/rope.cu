extern "C" __global__ void add_bias_kernel(
    float* output,
    const float* bias,
    int n
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < n) {
        output[i] += bias[i];
    }
}


extern "C" __global__ void rope_kernel(
    float* output,
    const float* input,
    const float* factors,
    int n,
    int head_dim,
    int dims,
    const int* pos_ptr,
    float freq_base,
    float rope_scale,
    int neox,
    int use_factors
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx >= n) {
        return;
    }

    int pos = *pos_ptr;
    int dim = idx % head_dim;

    if (dim >= dims) {
        output[idx] = input[idx];
        return;
    }

    int pair_i = neox
        ? (dim < dims / 2 ? dim : dim - dims / 2)
        : dim / 2;

    int a = neox ? pair_i : 2 * pair_i;
    int b = neox ? pair_i + dims / 2 : 2 * pair_i + 1;

    int base = idx - dim;

    float theta = (float)pos
                * powf(freq_base, -(2.0f * (float)pair_i) / (float)dims)
                / rope_scale;


    if (use_factors != 0) {
        theta /= factors[pair_i];
    }

    float c = cosf(theta);
    float s = sinf(theta);

    float x = input[base + a];
    float y = input[base + b];

    if (dim == a) {
        output[idx] = x * c - y * s;
    } else if (dim == b) {
        output[idx] = x * s + y * c;
    } else {
        output[idx] = input[idx];
    }
}


extern "C" __global__ void cache_append_kernel(
    float* k_cache,
    float* v_cache,
    const float* k,
    const float* v,
    int kv_size,
    const int* pos_ptr
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;

    if (i < kv_size) {
        int dst = *pos_ptr * kv_size + i;

        k_cache[dst] = k[i];
        v_cache[dst] = v[i];
    }
}


__device__ float block_reduce_max(float v, float* shared) {
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffff, v, o));
    }

    if (threadIdx.x % 32 == 0) {
        shared[threadIdx.x / 32] = v;
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        float m = shared[0];
        for (int w = 1; w < blockDim.x / 32; ++w) {
            m = fmaxf(m, shared[w]);
        }
        shared[0] = m;
    }

    __syncthreads();
    v = shared[0];
    __syncthreads();

    return v;
}

__device__ float block_reduce_sum(float v, float* shared) {
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, o);
    }

    if (threadIdx.x % 32 == 0) {
        shared[threadIdx.x / 32] = v;
    }

    __syncthreads();

    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int w = 0; w < blockDim.x / 32; ++w) {
            s += shared[w];
        }
        shared[0] = s;
    }

    __syncthreads();
    v = shared[0];
    __syncthreads();

    return v;
}


extern "C" __global__ void attention_kernel(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float* output,
    float* scores,
    int head_count,
    int head_count_kv,
    int head_dim,
    const int* pos_ptr,
    int max_seq
) {
    __shared__ float shared[32];
    // Lu sur le GPU pour qu'un CUDA Graph rejoue le bon token : seq_len = position + 1.
    int seq_len = *pos_ptr + 1;

    int head = blockIdx.x;

    if (head >= head_count || seq_len <= 0) {
        return;
    }

    int kv_head = head / (head_count / head_count_kv);
    int kv_stride = head_count_kv * head_dim;

    const float* qh = q + head * head_dim;
    float* sh = scores + (size_t)head * max_seq;
    float scale = rsqrtf((float)head_dim);

    float local_max = __int_as_float(0xff800000);

    for (int p = threadIdx.x; p < seq_len; p += blockDim.x) {
        const float* kp = k_cache + (size_t)p * kv_stride + kv_head * head_dim;

        float dot = 0.0f;
        for (int j = 0; j < head_dim; ++j) {
            dot += qh[j] * kp[j];
        }

        float s = dot * scale;
        sh[p] = s;
        local_max = fmaxf(local_max, s);
    }

    float max_score = block_reduce_max(local_max, shared);


    float local_sum = 0.0f;

    for (int p = threadIdx.x; p < seq_len; p += blockDim.x) {
        float e = expf(sh[p] - max_score);
        sh[p] = e;
        local_sum += e;
    }


    float inv_denominator = 1.0f / block_reduce_sum(local_sum, shared);

    for (int d = threadIdx.x; d < head_dim; d += blockDim.x) {
        const float* vd = v_cache + kv_head * head_dim + d;

        float acc = 0.0f;
        for (int p = 0; p < seq_len; ++p) {
            acc += sh[p] * vd[(size_t)p * kv_stride];
        }

        output[head * head_dim + d] = acc * inv_denominator;
    }
}
