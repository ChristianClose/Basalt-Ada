// src/prefill/moe_mxfp8_common.cuh - shared constants and device helpers for moe_mxfp8*.cu (no __global__ kernels).
#pragma once

#include "basalt/prefill/moe_mxfp8.hpp"
#include "basalt/prefill/mxfp8_scale.cuh"

#include "basalt/kernels/mma_e4m3.cuh"
#include "../kernels/cuda/mx_mma.cuh"
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstdlib>

#include "basalt/log.hpp"

namespace basalt::prefill::mxfp8 {

#if BASALT_CUDA_CC >= 89
namespace moe_mxfp8_detail {


constexpr int kTileTokens = 64;
constexpr int kBlockTiles = 2;
constexpr int kBT = kBlockTiles * kTileTokens;   // 128 tokens per CTA
constexpr int kBR = 128;                         // 128 weight rows per CTA (64 gate + 64 up for SWIGLU)
constexpr int kBK = 128;                         // 128 K per stage (= 1 block_mxfp8 = 4 x k32 MMA)
constexpr int kThreads = 256;                    // 8 warps: 2 (tokens) x 4 (weight rows)
constexpr int kNS = 2;                           // double-buffered cp.async stages
constexpr int kBlockBytes = 132;                 // sizeof(block_mxfp8): 4 UE8M0 + 128 E4M3
constexpr int kBRowStride = 144;                 // 16B-aligned staging per weight row (covers pad <= 12 + 132)
constexpr int kACodeBytes = kBT * kBK;           // 16384 B
constexpr int kAScaleBytes = kBT * 4;            // 512 B (1 uint32_t = 4 UE8M0 per row)
constexpr int kAStage = kACodeBytes + kAScaleBytes;
constexpr int kBStage = kBR * kBRowStride;       // 18432 B
constexpr int kSmemBytes = kNS * (kAStage + kBStage);   // 70656 B (< 99 KiB)
// MXFP4 weights (ggml block_mxfp4: a UE8M0 scale, then 16 bytes of E2M1 pairs, value j low nibble of byte j and value
// j + 16 its high nibble): a stage's 4 blocks a row land raw, and the MMA takes them as E2M1 (kind::mxf8f6f4 with B
// in E2M1, a code in bits 5..2 of its byte): the k32 step's b0 (values 4t..4t+3) and b1 (values 16+4t..16+4t+3) are the
// low and high nibbles of the same 4 bytes, each moved into place by a shift and a mask.
constexpr int kB4Block = 17;
constexpr int kB4Row = 4 * kB4Block;                      // 68 B a row a stage
constexpr int kB4RowStride = 80;                         // 16B-aligned staging including up to 12B before a row
constexpr int kB4CmRowStride = 76;                       // column-major weights' tile row: 4 scales, 64 B of codes, 8 B pad
constexpr int kB4Stage = kBR * kB4RowStride;             // holds kBR * kB4CmRowStride too
constexpr int kTileTokensW4 = 48;
constexpr int kBlockTilesW4 = 2;
constexpr int kBT4 = kBlockTilesW4 * kTileTokensW4;      // 96 tokens per CTA
static_assert(kBT == kBlockTokens, "non-W4 block tokens must match the header's kBlockTokens");
static_assert(kBT4 == kBlockTokensW4, "W4 block tokens must match the header's kBlockTokensW4");
constexpr int kACodeBytes4 = kBT4 * kBK;                 // 12288 B
constexpr int kAScaleBytes4 = kBT4 * 4;                  // 384 B (1 uint32_t = 4 UE8M0 per row)
constexpr int kAStage4 = kACodeBytes4 + kAScaleBytes4;
constexpr int kNS4 = 2;
constexpr int kSmemBytes4 = kNS4 * (kAStage4 + kB4Stage);   // 45824 B

inline void ck(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        basalt::log::error("basalt", "prefill mxfp8: %s: %s", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned addr) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
}
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_async16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_addr(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ int swa(int rr, int lb) { return rr * kBK + (lb ^ ((rr & 7) << 4)); }

#if BASALT_CUDA_CC >= 100
// B's type: E4M3, or E2M1 (a code in bits 5..2 of each byte, the rest zero).
template <int KS, bool BF4 = false>
__device__ __forceinline__ void mma_mxfp8(float* c, const unsigned* a, unsigned b0, unsigned b1, unsigned sfa,
                                          unsigned sfb) {
    constexpr unsigned short kBid = (unsigned short) KS;
    constexpr unsigned short kTid = 0;
    if constexpr (BF4) {
        // Each lane supplies one scale in its low byte. The K step selects the lane within the group.
        constexpr unsigned short scale_byte = 0, scale_lane = KS;
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e2m1.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                       "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(scale_byte), "h"(scale_lane));
    } else
        asm volatile("mma.sync.aligned.kind::mxf8f6f4.block_scale.scale_vec::1X.m16n8k32.row.col.f32.e4m3.e4m3.f32.ue8m0 "
                     "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%11,%12}, {%13}, {%14,%15};\n"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1),
                       "r"(sfa), "h"(kBid), "h"(kTid), "r"(sfb), "h"(kBid), "h"(kTid));
}
#else
// Four E2M1 codes (one a byte, low nibble) as four E4M3 codes: the same values.
__device__ __forceinline__ uint32_t e2m1_e4m3x4(uint32_t x) {
    const uint32_t m = x & 0x07070707u;
    const uint32_t sel = (m & 0x7u) | ((m >> 4) & 0x70u) | ((m >> 8) & 0x700u) | ((m >> 12) & 0x7000u);
    return __byte_perm(0x3C383000u, 0x4C484440u, sel) | ((x & 0x08080808u) << 4);
}

/// Scale byte KS of `w` (UE8M0, 2^(u - 127)) as a float: its bits moved into the exponent, without a branch. 0 is
/// 2^-127, the NaN byte 0xFF is 0.
template <int KS>
__device__ __forceinline__ float ue8m0_at(unsigned w) {
    unsigned e;
    if constexpr (KS == 3) e = (w >> 1) & 0x7F800000u;
    else e = (w << (23 - 8 * KS)) & 0x7F800000u;
    return __uint_as_float(e == 0x7F800000u ? 0u : max(e, 0x00400000u));
}
#endif


__device__ __forceinline__ float fast_tanh(float x) {
    float r;
    asm("tanh.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ float fast_sigmoid(float x) {
    float t, e, d, r;
    asm("mul.rn.ftz.f32 %0, %1, 0fBFB8AA3B;" : "=f"(t) : "f"(x));
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(e) : "f"(t));
    asm("add.rn.ftz.f32 %0, %1, 0f3F800000;" : "=f"(d) : "f"(e));
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(d));
    return r;
}

// GELU in its tanh form, as the decode path's grouped experts
__device__ __forceinline__ float gelu_tanh(float g) {
    return 0.5f * g * (1.0f + tanhf(0.7978845608028654f * (g + 0.044715f * g * g * g)));
}

// One warp's 128 contiguous elements of row r (4 MXFP8 32-element blocks, 4 elements a lane) as E4M3 codes and UE8M0
// block scales: packed uint32_t (4x E4M3) stores and one coalesced uint32_t (4x UE8M0) scale store a warp.
__device__ __forceinline__ void store_mxfp8_4(float4 v, int64_t r, int64_t cols, int g, int lane, uint8_t* __restrict__ codes,
                                              uint8_t* __restrict__ scales) {
    const int col = (g << 7) + (lane << 2);
    float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int m = 4; m >= 1; m >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, m));

    float inv;
    const uint8_t sb = block_scale(amax, inv);

    const uint16_t p0 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v.x * inv, v.y * inv), __NV_SATFINITE, __NV_E4M3);
    const uint16_t p1 = (uint16_t) __nv_cvt_float2_to_fp8x2(make_float2(v.z * inv, v.w * inv), __NV_SATFINITE, __NV_E4M3);
    *reinterpret_cast<uint32_t*>(codes + r * cols + col) = (uint32_t) p0 | ((uint32_t) p1 << 16);

    const uint32_t s0 = __shfl_sync(0xffffffffu, (uint32_t) sb, 0);
    const uint32_t s1 = __shfl_sync(0xffffffffu, (uint32_t) sb, 8);
    const uint32_t s2 = __shfl_sync(0xffffffffu, (uint32_t) sb, 16);
    const uint32_t s3 = __shfl_sync(0xffffffffu, (uint32_t) sb, 24);
    if (lane == 0) {
        *reinterpret_cast<uint32_t*>(scales + r * (cols >> 5) + (g << 2)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// One warp processes 128 contiguous elements of a row via vectorized float4 / uint2 loads.
// `first` / `end` (device): only rows [*first, *end), block x being row *first + x; null: rows [0, rows).
// `ids` (device, optional): row r reads row ids[r] of x.

// ---------------------------------------------------------------------------------------- GEMM

struct GemmArgs {
    const uint8_t* base;
    const unsigned long long* blobs;
    size_t stride, w_off;
    const uint8_t* a_codes;
    const uint8_t* a_scales;
    const int32_t *bounds, *blk_off, *ids, *dst_ids, *dst_tok;
    const float* dst_weights;
    float* dst;
    uint16_t* dst_f16;
    int64_t ld_dst;
    int n, w_cols, half, row_tiles;
    float gate_softcap, up_softcap;
    bool gelu;
    uint8_t* mx_codes;   // the plain product's squared-ReLU rows as MXFP8 planes (codes, then scales), in place of dst
    uint8_t* mx_scales;
    float relu2_cap;
};

template <bool SWIGLU>
__device__ __forceinline__ int b_row(int rb, int sr, int half) {
    return SWIGLU ? (sr < 64 ? rb * 64 + sr : half + rb * 64 + (sr - 64)) : rb * kBR + sr;
}
template <bool SWIGLU>
__device__ __forceinline__ int b_tile_row(int warp_n, int r) {
    return SWIGLU ? (r < 2 ? warp_n * 16 + r * 8 : 64 + warp_n * 16 + (r - 2) * 8) : warp_n * 32 + r * 8;
}

// Column-major MXFP4 weights (Product::colmajor_w4): group cg of 32 columns is at cg * (w_rows * 17) - the w_rows
// rows' UE8M0 scales, then its 32 columns of w_rows / 2 bytes, byte ch * 32 + k of a column holding row ch * 64 + k's
// E2M1 code (low nibble) and row ch * 64 + 32 + k's (high). A stage's weights come through registers: a thread loads 16
// bytes of the tile's 64 in columns m and m + 16 of one group (32 rows' nibble pairs), the first warp the scales, and
// cm_store writes them transposed into a [128 rows][4 scales | 4 x 16 B of pairs] tile, the bytes of the row-major
// blocks in the order the MMA reads them, so the products are those of the row-major layout bit for bit.
struct CmRegs {
    uint4 a, b, sc;
};
__device__ __forceinline__ uint4 ld_cg_u4(const void* p) {
    uint4 r;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];\n" : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}
__device__ __forceinline__ void cm_load(CmRegs& r, const uint8_t* w_src, int64_t w_rows, int kt, int rb) {
    const int t = threadIdx.x, gi = t >> 6, m = (t >> 2) & 15, part = t & 3;
    const size_t gbytes = (size_t) w_rows * kB4Block, cstride = (size_t) w_rows / 2;
    const uint8_t* col = w_src + (size_t) (kt * 4 + gi) * gbytes + (size_t) w_rows + (size_t) rb * 64 + part * 16;
    r.a = ld_cg_u4(col + (size_t) m * cstride);
    r.b = ld_cg_u4(col + (size_t) (m + 16) * cstride);
    if (t < 32) r.sc = ld_cg_u4(w_src + (size_t) (kt * 4 + (t >> 3)) * gbytes + (size_t) rb * kBR + (t & 7) * 16);
}
// Byte row_in_4 of the word held by lanes base_lane + {0, 1, 2, 3} * stride, gathered into one word.
__device__ __forceinline__ uint32_t cm_xpose4(uint32_t v, int base_lane, int stride, int row_in_4) {
    const uint32_t v0 = __shfl_sync(0xffffffffu, v, base_lane);
    const uint32_t v1 = __shfl_sync(0xffffffffu, v, base_lane + stride);
    const uint32_t v2 = __shfl_sync(0xffffffffu, v, base_lane + 2 * stride);
    const uint32_t v3 = __shfl_sync(0xffffffffu, v, base_lane + 3 * stride);
    const uint32_t sel = 0x0040u + (uint32_t) row_in_4 * 0x0011u;
    return __byte_perm(__byte_perm(v0, v1, sel), __byte_perm(v2, v3, sel), 0x5410u);
}
// Every thread of the block takes part (warp shuffles), live warp or not.
__device__ __forceinline__ void cm_store(const CmRegs& r, uint8_t* bs) {
    const int t = threadIdx.x, lane = t & 31;
    const int gi = t >> 6, m = (t >> 2) & 15, mg = m >> 2, m2 = m & 3, part = t & 3;
    const int row0 = (part >> 1) * 64 + (part & 1) * 16 + m2;
    const int col_off = 4 + gi * 16 + mg * 4;
    const int base_lane = lane & ~12;
    const uint32_t A[4] = {r.a.x, r.a.y, r.a.z, r.a.w}, B[4] = {r.b.x, r.b.y, r.b.z, r.b.w};
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        // a row's byte: column m's code low, column m + 16's high; four adjacent columns transposed into one word
        const uint32_t lo = (A[w] & 0x0F0F0F0Fu) | ((B[w] & 0x0F0F0F0Fu) << 4);
        const uint32_t hi = ((A[w] >> 4) & 0x0F0F0F0Fu) | (B[w] & 0xF0F0F0F0u);
        *reinterpret_cast<uint32_t*>(bs + (row0 + 4 * w) * kB4CmRowStride + col_off) = cm_xpose4(lo, base_lane, 4, m2);
        *reinterpret_cast<uint32_t*>(bs + (row0 + 32 + 4 * w) * kB4CmRowStride + col_off) = cm_xpose4(hi, base_lane, 4, m2);
    }
    if (t < 32) {
        const uint32_t S[4] = {r.sc.x, r.sc.y, r.sc.z, r.sc.w};
        const int gi_s = t >> 3, blk_s = t & 7;
#pragma unroll
        for (int w = 0; w < 4; ++w)
            *reinterpret_cast<uint32_t*>(bs + (blk_s * 16 + 4 * w + gi_s) * kB4CmRowStride) = cm_xpose4(S[w], blk_s, 8, gi_s);
    }
}


}  // namespace moe_mxfp8_detail
#endif  // BASALT_CUDA_CC >= 89
}  // namespace basalt::prefill::mxfp8
