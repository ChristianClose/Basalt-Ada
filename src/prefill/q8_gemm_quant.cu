// src/prefill/q8_gemm_quant.cu - Q8 plane quantizer and scale-transpose kernels and launchers.
#include "q8_gemm_common.cuh"

namespace basalt::prefill::q8 {
namespace {
using namespace q8_gemm_detail;

__global__ void quantize_q8_planes_vec4_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                               int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b0 = (((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 4;
    const int lane = (int) (threadIdx.x & 31);
    const int sub = lane >> 3, idx = (lane & 7) * 4;
    const int64_t b = b0 + sub;
    if (b >= rows * nb) return;
    const int64_t r = b / nb, k = b - r * nb;
    const float4 v = *reinterpret_cast<const float4*>(x + r * ld + (k << 5) + idx);
    const unsigned mask = 0xffu << (sub * 8);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    char4 q{(signed char) __float2int_rn(v.x * id), (signed char) __float2int_rn(v.y * id),
            (signed char) __float2int_rn(v.z * id), (signed char) __float2int_rn(v.w * id)};
    *reinterpret_cast<char4*>(codes + r * cols + (k << 5) + idx) = q;
    if ((lane & 7) == 0) scales[k * sc_ld + r] = d;
}

__global__ void quantize_q8_planes_scalar_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld,
                                                 int64_t sc_ld, int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const float v = x[r * ld + (k << 5) + lane];
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    codes[r * cols + (k << 5) + lane] = (int8_t) __float2int_rn(v * id);
    if (lane == 0) scales[k * sc_ld + r] = d;
}

// quantize_q8_planes_vec4_kernel over 16-bit rows: a warp takes four blocks of 32, a lane four values (8 bytes)
__global__ void quantize_q8_planes_h4_kernel(const uint16_t* __restrict__ x, bool bf16, int64_t rows, int64_t cols,
                                             int64_t ld, int64_t sc_ld, int8_t* __restrict__ codes,
                                             float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b0 = (((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5) * 4;
    const int lane = (int) (threadIdx.x & 31);
    const int sub = lane >> 3, idx = (lane & 7) * 4;
    const int64_t b = b0 + sub;
    if (b >= rows * nb) return;
    const int64_t r = b / nb, k = b - r * nb;
    const uint2 u = *reinterpret_cast<const uint2*>(x + r * ld + (k << 5) + idx);
    const auto wide = [bf16](uint32_t h) {
        return bf16 ? __uint_as_float(h << 16) : __half2float(__ushort_as_half((unsigned short) h));
    };
    const float v0 = wide(u.x & 0xffffu), v1 = wide(u.x >> 16), v2 = wide(u.y & 0xffffu), v3 = wide(u.y >> 16);
    const unsigned mask = 0xffu << (sub * 8);
    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    char4 q{(signed char) __float2int_rn(v0 * id), (signed char) __float2int_rn(v1 * id),
            (signed char) __float2int_rn(v2 * id), (signed char) __float2int_rn(v3 * id)};
    *reinterpret_cast<char4*>(codes + r * cols + (k << 5) + idx) = q;
    if ((lane & 7) == 0) scales[k * sc_ld + r] = d;
}

// quantize_q8_planes_scalar_kernel over 16-bit rows (one warp a block of 32)
__global__ void quantize_q8_planes_h_kernel(const uint16_t* __restrict__ x, bool bf16, int64_t rows, int64_t cols,
                                            int64_t ld, int64_t sc_ld, int8_t* __restrict__ codes,
                                            float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const uint16_t u = x[r * ld + (k << 5) + lane];
    const float v = bf16 ? __uint_as_float((uint32_t) u << 16) : __half2float(__ushort_as_half(u));
    float amax = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax * (1.0f / 127.0f), id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    codes[r * cols + (k << 5) + lane] = (int8_t) __float2int_rn(v * id);
    if (lane == 0) scales[k * sc_ld + r] = d;
}

// one Q8_0 block a warp: lane l moves code l; lane 0 the scale, into the transposed plane (row r's block k at
// k * sc_ld + r)
__global__ void from_q8_0_kernel(const uint8_t* __restrict__ blocks, int64_t row0, int64_t rows, int64_t nb,
                                 int64_t sc_ld, int8_t* __restrict__ codes, uint16_t* __restrict__ scales_t) {
    const int64_t b = ((int64_t) blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    if (b >= rows * nb) return;
    const int lane = (int) (threadIdx.x & 31);
    const int64_t r = b / nb, k = b - r * nb;
    const uint8_t* bp = blocks + ((row0 + r) * nb + k) * 34;
    codes[(r * nb + k) * 32 + lane] = (int8_t) bp[2 + lane];
    if (lane == 0) scales_t[k * sc_ld + r] = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
}

__global__ void zero_scale_tail_kernel(int64_t rows, int64_t nb, int64_t sc_ld, uint16_t* __restrict__ scales_t) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t pad = sc_ld - rows;
    if (i >= nb * pad) return;
    scales_t[(i / pad) * sc_ld + rows + i % pad] = 0;
}

__global__ void transpose_scales_kernel(const uint16_t* __restrict__ src, int64_t rows, int64_t nb, int64_t dst_ld,
                                        uint16_t* __restrict__ dst) {
    const int64_t col = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t kb = (int64_t) blockIdx.y * blockDim.y + threadIdx.y;
    if (col >= dst_ld || kb >= nb) return;
    dst[kb * dst_ld + col] = col < rows ? src[col * nb + kb] : (uint16_t) 0;
}


}  // namespace

size_t act_bytes(int64_t rows, int64_t cols) {
    return scale_off(rows, cols) + (size_t) (cols >> 5) * (size_t) act_scale_ld(rows) * sizeof(float);
}

float* act_scales(void* act, int64_t rows, int64_t cols) {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(act) + scale_off(rows, cols));
}

size_t scale_plane_bytes(int64_t rows, int64_t cols) {
    return (size_t) (cols >> 5) * (size_t) scale_plane_ld(rows) * sizeof(uint16_t);
}

void transpose_scales(const uint16_t* row_major, int64_t rows, int64_t cols, uint16_t* col_major, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if (cols % 32 != 0) {
        basalt::log::error("basalt", "prefill q8: transpose_scales cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nb = cols >> 5;
    const int64_t dst_ld = scale_plane_ld(rows);
    const dim3 blk(32, 8);
    const dim3 grd((unsigned) ((dst_ld + 31) / 32), (unsigned) ((nb + 7) / 8));
    transpose_scales_kernel<<<grd, blk, 0, (cudaStream_t) stream>>>(row_major, rows, nb, dst_ld, col_major);
    ck("transpose_scales");
}

void quantize(const float* x, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0) {
        basalt::log::error("basalt", "prefill q8: quantize cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nblocks = rows * (cols >> 5);
    if (((uintptr_t) x & 15) == 0 && (ld & 3) == 0 && (((uintptr_t) act) & 3) == 0) {
        const unsigned grid = (unsigned) (((nblocks + 3) / 4 + 7) / 8);
        quantize_q8_planes_vec4_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    } else {
        const unsigned grid = (unsigned) ((nblocks + 7) / 8);
        quantize_q8_planes_scalar_kernel<<<grid, 256, 0, (cudaStream_t) stream>>>(
            x, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    }
    ck("quantize");
}

void quantize_h(const uint16_t* x, bool bf16, int64_t rows, int64_t cols, int64_t ld, void* act, void* stream) {
    if (rows <= 0) return;
    if (cols % 64 != 0) {
        basalt::log::error("basalt", "prefill q8: quantize cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nblocks = rows * (cols >> 5);
    if (((uintptr_t) x & 7) == 0 && (ld & 3) == 0 && (((uintptr_t) act) & 3) == 0) {
        quantize_q8_planes_h4_kernel<<<(unsigned) (((nblocks + 3) / 4 + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            x, bf16, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    } else {
        quantize_q8_planes_h_kernel<<<(unsigned) ((nblocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
            x, bf16, rows, cols, ld, act_scale_ld(rows), static_cast<int8_t*>(act), act_scales(act, rows, cols));
    }
    ck("quantize_h");
}

void from_q8_0(const void* blocks, int64_t row0, int64_t rows, int64_t cols, int8_t* codes, uint16_t* scales_t,
               void* stream) {
    if (rows <= 0) return;
    if (cols % 32 != 0) {
        basalt::log::error("basalt", "prefill q8: from_q8_0 cols %lld", (long long) cols);
        std::exit(1);
    }
    const int64_t nb = cols >> 5, sc_ld = scale_plane_ld(rows);
    const int64_t nblocks = rows * nb;
    from_q8_0_kernel<<<(unsigned) ((nblocks + 7) / 8), 256, 0, (cudaStream_t) stream>>>(
        static_cast<const uint8_t*>(blocks), row0, rows, nb, sc_ld, codes, scales_t);
    if (sc_ld > rows) {
        const int64_t n = nb * (sc_ld - rows);
        zero_scale_tail_kernel<<<(unsigned) ((n + 255) / 256), 256, 0, (cudaStream_t) stream>>>(rows, nb, sc_ld, scales_t);
    }
    ck("from_q8_0");
}


}  // namespace basalt::prefill::q8
