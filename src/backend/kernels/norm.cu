__device__ __forceinline__ float warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffff, value, offset);
    }

    return value;
}

extern "C" __global__ void rms_norm_kernel(
    float* out,
    const float* x,
    const float* w,
    int dim,
    float eps
) {
    __shared__ float partial[32];

    const float* xg = x + (size_t)blockIdx.x * dim;
    float* og = out + (size_t)blockIdx.x * dim;

    float sum = 0.0f;

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        sum += xg[i] * xg[i];
    }

    sum = warp_sum(sum);

    int lane = threadIdx.x % 32;
    int warp = threadIdx.x / 32;

    if (lane == 0) {
        partial[warp] = sum;
    }

    __syncthreads();

    if (warp == 0) {
        int n_warps = blockDim.x / 32;
        sum = lane < n_warps ? partial[lane] : 0.0f;
        sum = warp_sum(sum);

        if (lane == 0) {
            partial[0] = sum;
        }
    }

    __syncthreads();

    float scale = rsqrtf(partial[0] / (float)dim + eps);

    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        og[i] = xg[i] * scale * w[i];
    }
}
