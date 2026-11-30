__device__ __forceinline__ float half_to_float(unsigned short h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}


__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor_sync(0xffffffff, v, offset);
    }
    return v;
}

extern "C" __global__ void gemv_q8_0_kernel(
    const int4* qs,
    const unsigned short* d,
    const float4* x,
    float* y,
    int rows,
    int cols
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;

    if (row >= rows) {
        return;
    }

    int n16 = cols / 16;
    const int4* q_row = qs + (size_t)row * n16;
    const unsigned short* d_row = d + (size_t)row * (cols / 32);

    float sum = 0.0f;

    for (int i = lane; i < n16; i += 32) {
        int4 q = q_row[i];
        const signed char* b = (const signed char*)&q;
        const float4* xv = x + i * 4;

        float acc = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float4 xx = xv[k];
            acc += b[4*k] * xx.x + b[4*k+1] * xx.y + b[4*k+2] * xx.z + b[4*k+3] * xx.w;
        }

        sum += half_to_float(d_row[i / 2]) * acc;
    }

    sum = warp_sum(sum);

    if (lane == 0) {
        y[row] = sum;
    }
}


extern "C" __global__ void gemv_f16_kernel(
    const unsigned short* w,
    const float* x,
    float* y,
    int rows,
    int cols
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;

    if (row >= rows) {
        return;
    }

    const unsigned short* w_row = w + (size_t)row * cols;

    float sum = 0.0f;

    for (int c = lane; c < cols; c += 32) {
        sum += half_to_float(w_row[c]) * x[c];
    }

    sum = warp_sum(sum);

    if (lane == 0) {
        y[row] = sum;
    }
}


extern "C" __global__ void gemv_q4_k_kernel(
    const unsigned char* w,
    const float* x,
    float* y,
    int rows,
    int cols
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;

    if (row >= rows) {
        return;
    }

    int nb = cols / 256;
    const unsigned char* w_row = w + (size_t)row * nb * 144;

    int j = lane / 8;
    int l = (lane % 8) * 4;
    float sum = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = w_row + b * 144;
        float d = half_to_float(*(const unsigned short*)blk);
        float dmin = half_to_float(*(const unsigned short*)(blk + 2));
        const unsigned char* sc = blk + 4;
        unsigned int q = *(const unsigned int*)(blk + 16 + j * 32 + l);

        int s1 = 2 * j, s2 = 2 * j + 1;
        float sc1, m1, sc2, m2;
        if (s1 < 4) { sc1 = sc[s1] & 63; m1 = sc[s1 + 4] & 63; }
        else { sc1 = (sc[s1 + 4] & 0xF) | ((sc[s1 - 4] >> 6) << 4); m1 = (sc[s1 + 4] >> 4) | ((sc[s1] >> 6) << 4); }
        if (s2 < 4) { sc2 = sc[s2] & 63; m2 = sc[s2 + 4] & 63; }
        else { sc2 = (sc[s2 + 4] & 0xF) | ((sc[s2 - 4] >> 6) << 4); m2 = (sc[s2 + 4] >> 4) | ((sc[s2] >> 6) << 4); }

        float4 xl = *(const float4*)(x + b * 256 + j * 64 + l);
        float4 xh = *(const float4*)(x + b * 256 + j * 64 + 32 + l);

        float dl = (q & 0xF) * xl.x + ((q >> 8) & 0xF) * xl.y + ((q >> 16) & 0xF) * xl.z + ((q >> 24) & 0xF) * xl.w;
        float dh = ((q >> 4) & 0xF) * xh.x + ((q >> 12) & 0xF) * xh.y + ((q >> 20) & 0xF) * xh.z + (q >> 28) * xh.w;
        float sl = xl.x + xl.y + xl.z + xl.w;
        float sh = xh.x + xh.y + xh.z + xh.w;

        sum += d * (sc1 * dl + sc2 * dh) - dmin * (m1 * sl + m2 * sh);
    }

    sum = warp_sum(sum);

    if (lane == 0) {
        y[row] = sum;
    }
}


extern "C" __global__ void gemv_q6_k_kernel(
    const unsigned char* w,
    const float* x,
    float* y,
    int rows,
    int cols
) {
    int row = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    int lane = threadIdx.x % 32;

    if (row >= rows) {
        return;
    }

    int nb = cols / 256;
    const unsigned char* w_row = w + (size_t)row * nb * 210;

    int n = lane / 16;
    int l = (lane % 16) * 2;
    int is = l / 16;
    float sum = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const unsigned char* blk = w_row + b * 210;
        const unsigned char* ql = blk + 64 * n;
        const unsigned char* qh = blk + 128 + 32 * n;
        const signed char* sc = (const signed char*)(blk + 192 + 8 * n);
        float d = half_to_float(*(const unsigned short*)(blk + 208));

        unsigned short a = *(const unsigned short*)(ql + l);
        unsigned short c = *(const unsigned short*)(ql + l + 32);
        unsigned short h = *(const unsigned short*)(qh + l);
        const float* xb = x + b * 256 + 128 * n + l;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        #pragma unroll
        for (int k = 0; k < 2; ++k) {
            int lo = (a >> (8 * k)) & 0xFF, lo2 = (c >> (8 * k)) & 0xFF, hi = (h >> (8 * k)) & 0xFF;
            acc[0] += (float)(((lo & 0xF) | ((hi & 3) << 4)) - 32) * xb[k];
            acc[1] += (float)(((lo2 & 0xF) | (((hi >> 2) & 3) << 4)) - 32) * xb[k + 32];
            acc[2] += (float)(((lo >> 4) | (((hi >> 4) & 3) << 4)) - 32) * xb[k + 64];
            acc[3] += (float)(((lo2 >> 4) | (((hi >> 6) & 3) << 4)) - 32) * xb[k + 96];
        }

        sum += d * (sc[is] * acc[0] + sc[is + 2] * acc[1] + sc[is + 4] * acc[2] + sc[is + 6] * acc[3]);
    }

    sum = warp_sum(sum);

    if (lane == 0) {
        y[row] = sum;
    }
}