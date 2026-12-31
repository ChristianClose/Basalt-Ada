// src/kernels/cuda/gdn_window.cu - see include/basalt/kernels/gdn_window.hpp: the recurrence stage.
//
// Built with the flags of verify_kernels.cu, whose kernels it fuses: gdn_conv_l2_multi (conv1d + SiLU + q/k L2
// norm), gdn_ab_multi (alpha/beta gates), gdn_step_norm_multi (the recurrence and the gated RMS norm).  The q8_1 of
// the output is native_quantize_q8_1's (a fast-math file), its two divisions written as the instruction it uses.
//
// A four-block cluster handles one or two value heads. For each head, block `rank` owns state columns [32 rank, 32 rank + 32), thread
// (warp rg, lane c) the rows [32 rg, 32 rg + 32) of column 32 rank + c, as gdn_step_commit_kernel splits them.
// Each column's sums are the reference's: four 32-row fmaf chains added in row-group order.  The head's RMS norm
// adds the four warps' butterflies in rank order through distributed shared memory. A warp computes a token's
// alpha and beta and pushes both to all four ranks before the grid dependency wait.
#include "gdn_window_common.cuh"

namespace basalt::kernels {
namespace {

#if !DM_REC_NO_CLUSTERS
// Two independent 128-thread heads share the same four-block cluster. Both halves
// run the same token count and take the same barriers. Read gate weights directly
// to leave the two heads' state within one block's static shared-memory budget.
template<int MAXT, int NJ, bool TREE>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(2 * S, 2) rec_pair_kernel(const DecRecArgs a, int T) {
    __shared__ RecResultSmem<rec_rows(MAXT)> sm[2];
    cg::cluster_group cl = cg::this_cluster();
    const int slot = threadIdx.x / S;
    rec_block<MAXT, NJ, false, false, true, TREE>(a, T, 2 * (blockIdx.x / 4) + slot, blockIdx.x % 4, sm[slot], &cl);
}
template<int MAXT, int NJ>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(S) rec_kernel(const DecRecArgs a, int T) {
    __shared__ RecSmem<NJ, rec_rows(MAXT)> sm;
    cg::cluster_group cl = cg::this_cluster();
    rec_block<MAXT, NJ, false>(a, T, blockIdx.x / 4, blockIdx.x % 4, sm, &cl);
}
template<int NJ>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(S) rec_tree32_kernel(const DecRecArgs a, int T) {
    extern __shared__ __align__(16) unsigned char dyn_smem[];
    auto& sm = *reinterpret_cast<RecSmem<NJ, 32>*>(dyn_smem);
    cg::cluster_group cl = cg::this_cluster();
    rec_block<32, NJ, false>(a, T, blockIdx.x / 4, blockIdx.x % 4, sm, &cl);
}
#endif  // !DM_REC_NO_CLUSTERS

template<int MAXT, int NJ>
__global__ void __launch_bounds__(S) rec_split_kernel(const DecRecArgs a, int T) {
    __shared__ RecSmem<NJ, rec_rows(MAXT), true> sm;
    rec_block<MAXT, NJ, true>(a, T, blockIdx.x / 4, blockIdx.x % 4, sm, nullptr);
}
template<int NJ>
__global__ void __launch_bounds__(S) rec_tree32_split_kernel(const DecRecArgs a, int T) {
    extern __shared__ __align__(16) unsigned char dyn_smem[];
    auto& sm = *reinterpret_cast<RecSmem<NJ, 32, true>*>(dyn_smem);
    rec_block<32, NJ, true>(a, T, blockIdx.x / 4, blockIdx.x % 4, sm, nullptr);
}

// A segment's arguments: its state, its window rows and, with `dst`, its own sequence's rows
__device__ __forceinline__ DecRecArgs seg_args(const DecRecArgs& a0, const SegRow& r, size_t state_off, const SegDst* dst,
                                               size_t off_c, size_t off_hv) {
    DecRecArgs a = a0;
    const size_t vd = (size_t) S * a.h_v, r0 = (size_t) r.row0;
    a.state = r.gdn + state_off;
    a.tree_parent = r.tree_parent;
    a.qkv += r0 * a.C; a.x += r0 * a.n_embd; a.z += r0 * vd;
    if (!dst) {
        a.h += r0 * a.C;
        a.gate += r0 * a.h_v; a.beta += r0 * a.h_v;
    } else {   // the segment's own rows in its sequence
        const SegDst d = dst[blockIdx.y];
        a.h = d.h + off_c;
        a.gate = d.gate + off_hv;
        a.beta = d.beta + off_hv;
        a.qkv_out = d.qkv + off_c;
    }
    if (a.y) a.y += r0 * vd;
    if (a.y16) a.y16 += r0 * vd;
    if (a.o) a.o += r0 * vd;
    a.yq = static_cast<char*>(a.yq) + r0 * (vd / 32) * sizeof(Q81);
    return a;
}

// rec_kernel over a segmented window: cluster row y is a window row, of which only a segment's first works, on the
// segment's rows and state
#if !DM_REC_NO_CLUSTERS
template<int MAXT, int NJ>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(S) rec_seg_kernel(const DecRecArgs a0, const SegRow* rows,
                                                                              size_t state_off, const SegDst* dst,
                                                                              size_t off_c, size_t off_hv) {
    const SegRow r = rows[blockIdx.y];
    if (r.j != 0) return;
    __shared__ RecSmem<NJ, rec_rows(MAXT)> sm;
    cg::cluster_group cl = cg::this_cluster();
    rec_block<MAXT, NJ, false>(seg_args(a0, r, state_off, dst, off_c, off_hv), r.n, blockIdx.x / 4, blockIdx.x % 4, sm, &cl);
}
#endif  // !DM_REC_NO_CLUSTERS

// a 4-byte cp.async into shared memory (the segment kernels gather their rows with these, all in flight together)
__device__ __forceinline__ void cp_async4(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" ::"r"((uint32_t) __cvta_generic_to_shared(dst)), "l"(src) : "memory");
}
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.commit_group;" ::: "memory");
    asm volatile("cp.async.wait_all;" ::: "memory");
}

// dec_gdn_rec_seg_split's first kernel: every segment's conv1d + SiLU, once per channel, with the q/k L2 norm and
// rec_block's writes before its recurrence (h, the raw channels with dst, the gates for the commit).  Block x < h_k: the
// q and k channels of key head x (thread tid = channel tid of the head, as rec_block's cq / ck); else value head
// x - h_k's v channels (thread tid = column tid, as rec_block's cv).  The raw rows sit in shared memory, so a tree's
// parent rows are read by index.
template<int MAXT>
struct SegConvSmem {
    float x[2][MAXT][S];
    float part[2][MAXT][RG];
};
template<int MAXT>
__global__ void __launch_bounds__(S) seg_conv_kernel(const DecRecArgs a0, const SegRow* rows, size_t state_off,
                                                     const SegDst* dst, size_t off_c, size_t off_hv, const float* gates,
                                                     int n_tok) {
    const SegRow r = rows[blockIdx.y];
    if (r.j != 0) return;
    __shared__ SegConvSmem<MAXT> sm;
    const DecRecArgs a = seg_args(a0, r, state_off, dst, off_c, off_hv);
    const int T = r.n, tid = threadIdx.x, rg = tid / 32, lane = tid % 32;
    const int qk = S * a.h_k, C = a.C;
    const float* hist = a.state + (size_t) S * a.h_v * S;
    const bool is_tree = a.tree_parent != nullptr;
    const auto conv = [&](const float (&h)[3], const float (&w)[4], const float* xs, int t) {   // conv_silu(_tree)'s sums
        float v0, v1, v2;
        if (is_tree) {
            const int p1 = a.tree_parent[t];
            const int p2 = p1 >= 0 ? a.tree_parent[p1] : -1;
            const int p3 = p2 >= 0 ? a.tree_parent[p2] : -1;
            v2 = p1 >= 0 ? xs[p1 * S] : h[2];
            v1 = p2 >= 0 ? xs[p2 * S] : (p1 >= 0 ? h[2] : h[1]);
            v0 = p3 >= 0 ? xs[p3 * S] : (p2 >= 0 ? h[2] : (p1 >= 0 ? h[1] : h[0]));
        } else {
            v0 = t < 3 ? h[t] : xs[(t - 3) * S];
            v1 = t + 1 < 3 ? h[t + 1] : xs[(t - 2) * S];
            v2 = t + 2 < 3 ? h[t + 2] : xs[(t - 1) * S];
        }
        float sum = v0 * w[0] + v1 * w[1] + v2 * w[2] + xs[t * S] * w[3];
        return sum / (1.0f + __expf(-sum));
    };
    if ((int) blockIdx.x < a.h_k) {   // key head qh's q and k channels
        const int qh = blockIdx.x, cq = qh * S + tid, ck = qk + qh * S + tid;
        float wq[4], wk[4], hq[3], hk[3];
#pragma unroll
        for (int j = 0; j < 4; ++j) { wq[j] = a.conv_w[cq * 4 + j]; wk[j] = a.conv_w[ck * 4 + j]; }
#pragma unroll
        for (int j = 0; j < 3; ++j) { hq[j] = hist[cq * 3 + j]; hk[j] = hist[ck * 3 + j]; }
        pdl_wait();
        float yq[MAXT], yk[MAXT];
        for (int t = 0; t < T; ++t) {
            cp_async4(&sm.x[0][t][tid], a.qkv + (size_t) t * C + cq);
            cp_async4(&sm.x[1][t][tid], a.qkv + (size_t) t * C + ck);
        }
        cp_async_wait();
        if (a.qkv_out != nullptr)
            for (int t = 0; t < T; ++t) { a.qkv_out[(size_t) t * C + cq] = sm.x[0][t][tid]; a.qkv_out[(size_t) t * C + ck] = sm.x[1][t][tid]; }
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            yq[t] = conv(hq, wq, &sm.x[0][0][tid], t);
            yk[t] = conv(hk, wk, &sm.x[1][0][tid], t);
            float sq = yq[t] * yq[t], sk = yk[t] * yk[t];
            for (int o = 16; o > 0; o >>= 1) {
                sq += __shfl_xor_sync(0xffffffffu, sq, o);
                sk += __shfl_xor_sync(0xffffffffu, sk, o);
            }
            if (lane == 0) { sm.part[0][t][rg] = sq; sm.part[1][t][rg] = sk; }
        }
        __syncthreads();
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            const float ssq = sm.part[0][t][0] + sm.part[0][t][1] + sm.part[0][t][2] + sm.part[0][t][3];
            const float ssk = sm.part[1][t][0] + sm.part[1][t][1] + sm.part[1][t][2] + sm.part[1][t][3];
            a.h[(size_t) t * C + cq] = yq[t] * rsqrtf(ssq + a.eps);
            a.h[(size_t) t * C + ck] = yk[t] * rsqrtf(ssk + a.eps);
        }
    } else {   // value head gh's v channels, and its gates for the commit
        const int gh = blockIdx.x - a.h_k, cv = 2 * qk + gh * S + tid;
        float wv[4], hv[3];
#pragma unroll
        for (int j = 0; j < 4; ++j) wv[j] = a.conv_w[cv * 4 + j];
#pragma unroll
        for (int j = 0; j < 3; ++j) hv[j] = hist[cv * 3 + j];
        pdl_wait();
        for (int t = 0; t < T; ++t) cp_async4(&sm.x[0][t][tid], a.qkv + (size_t) t * C + cv);
        cp_async_wait();
        if (a.qkv_out != nullptr)
            for (int t = 0; t < T; ++t) a.qkv_out[(size_t) t * C + cv] = sm.x[0][t][tid];
#pragma unroll
        for (int t = 0; t < MAXT; ++t) {
            if (t >= T) break;
            a.h[(size_t) t * C + cv] = conv(hv, wv, &sm.x[0][0][tid], t);
        }
        if (tid < T) {
            const float* ga = gates + (size_t) r.row0 * a.h_v;   // dec_gdn_gates' rows: alpha [n_tok][h_v], then beta
            a.gate[(size_t) tid * a.h_v + gh] = ga[(size_t) tid * a.h_v + gh];
            a.beta[(size_t) tid * a.h_v + gh] = ga[((size_t) n_tok + tid) * a.h_v + gh];
        }
    }
}

// dec_gdn_rec_seg_split's recurrence: rec_block's sums (SPLIT) for block (value head x / 4, column group x % 4) of
// segment row y, on the normalized q/k and conv'd v seg_conv_kernel left in h and the gates of dec_gdn_gates.  The
// state is loaded before the wait; one barrier a chain row (the reductions alternate between two buffers).
template<int MAXT>
struct SegRecSmem {
    float qn[MAXT][S], kn[MAXT][S];
    float v[MAXT][32];
    float red_kv[2][RG][32], red_o[2][RG][32];
    float g[MAXT], b[MAXT], gt[MAXT];
};
template<int MAXT>
__global__ void __launch_bounds__(S, 4) rec_split_seg_kernel(const DecRecArgs a0, const SegRow* rows, size_t state_off,
                                                             const SegDst* dst, size_t off_c, size_t off_hv,
                                                             const float* gates, int n_tok) {
    const SegRow r = rows[blockIdx.y];
    if (r.j != 0) return;
    __shared__ SegRecSmem<MAXT> sm;
    const DecRecArgs a = seg_args(a0, r, state_off, dst, off_c, off_hv);
    const int T = r.n, head = blockIdx.x / 4, rank = blockIdx.x % 4;
    const int rg = threadIdx.x / 32, lane = threadIdx.x % 32, tid = threadIdx.x;
    const int col = rank * 32 + lane, gh = head, qh = head % a.h_k;
    const int qk = S * a.h_k, value_dim = S * a.h_v, C = a.C;
    float s[RPG];
    const float* base = a.state + ((size_t) (rg * RPG) * a.h_v + gh) * S + col;
    const size_t row_stride = (size_t) a.h_v * S;
#pragma unroll
    for (int i = 0; i < RPG; ++i) s[i] = base[i * row_stride];
    if (a.early_trigger) pdl_launch_dependents();   // the norm may launch
    pdl_wait();
    const float* ga = gates + (size_t) r.row0 * a.h_v;
    if (tid < T) { cp_async4(&sm.g[tid], ga + (size_t) tid * a.h_v + gh); cp_async4(&sm.b[tid], ga + ((size_t) n_tok + tid) * a.h_v + gh); }
    const int cq = qh * S + tid, ck = qk + qh * S + tid, cv = 2 * qk + gh * S + rank * 32;
    for (int t = 0; t < T; ++t) {
        cp_async4(&sm.qn[t][tid], a.h + (size_t) t * C + cq);
        cp_async4(&sm.kn[t][tid], a.h + (size_t) t * C + ck);
        if (rg == t % RG) cp_async4(&sm.v[t][lane], a.h + (size_t) t * C + cv + lane);
    }
    cp_async_wait();
    __syncthreads();
    float* out = a.o + head * S + col;
    if (a.tree_parent != nullptr) {   // rec_block's factorized tree recurrence
        const auto dot128 = [&](const float* x, const float* y) {
            float acc = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) acc = fmaf(x[lane + 32 * k], y[lane + 32 * k], acc);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, o);
            return acc;
        };
        for (int t = 0; t < T; ++t) {
            float kv = 0.0f, o = 0.0f;
#pragma unroll
            for (int i = 0; i < RPG; ++i) {
                kv = fmaf(s[i], sm.kn[t][rg * RPG + i], kv);
                o = fmaf(s[i], sm.qn[t][rg * RPG + i], o);
            }
            sm.red_kv[0][rg][lane] = kv;
            sm.red_o[0][rg][lane] = o;
            __syncthreads();
            if (rg == 0) {
                const int p = a.tree_parent[t];
                const float gp = p >= 0 ? sm.gt[p] : 0.0f;
                const float gtt = gp + sm.g[t];
                if (lane == 0) sm.gt[t] = gtt;
                const float exp_g = __expf(sm.g[t]);
                const float exp_gp = p >= 0 ? __expf(gp) : 1.0f;
                const float kv_base = sm.red_kv[0][0][lane] + sm.red_kv[0][1][lane] + sm.red_kv[0][2][lane] + sm.red_kv[0][3][lane];
                const float o_base = sm.red_o[0][0][lane] + sm.red_o[0][1][lane] + sm.red_o[0][2][lane] + sm.red_o[0][3][lane];
                float kv_col = exp_gp * kv_base;
                float o_col = exp_gp * o_base;
                for (int u = p; u >= 0; u = a.tree_parent[u]) {
                    const float dec = __expf(gp - sm.gt[u]);
                    const float kk = dot128(sm.kn[u], sm.kn[t]);
                    const float kq = dot128(sm.kn[u], sm.qn[t]);
                    const float du = dec * sm.v[u][lane];
                    kv_col = fmaf(kk, du, kv_col);
                    o_col = fmaf(kq, du, o_col);
                }
                const float dt_val = (sm.v[t][lane] - exp_g * kv_col) * sm.b[t];
                sm.v[t][lane] = dt_val;
                o_col = fmaf(dot128(sm.kn[t], sm.qn[t]), dt_val, exp_g * o_col);
                out[(size_t) t * value_dim] = o_col * rsqrtf((float) S);
            }
            __syncthreads();
        }
        return;
    }
    // the chain: row t's kv partials in red_kv[t & 1], its output partials in red_o[t & 1]; the barrier of row t + 1
    // (or the closing one) publishes row t's output partials, which warp 0 sums before it reaches the next barrier
    for (int t = 0; t < T; ++t) {
        const int u = t & 1;
        const float g = __expf(sm.g[t]);
        float kv = 0.0f;
#pragma unroll
        for (int i = 0; i < RPG; ++i) kv = fmaf(s[i], sm.kn[t][rg * RPG + i], kv);
        sm.red_kv[u][rg][lane] = kv;
        __syncthreads();
        if (rg == 0 && t > 0) {
            out[(size_t) (t - 1) * value_dim] = (sm.red_o[u ^ 1][0][lane] + sm.red_o[u ^ 1][1][lane] + sm.red_o[u ^ 1][2][lane] +
                                                  sm.red_o[u ^ 1][3][lane]) * rsqrtf((float) S);
        }
        const float kv_col = sm.red_kv[u][0][lane] + sm.red_kv[u][1][lane] + sm.red_kv[u][2][lane] + sm.red_kv[u][3][lane];
        const float delta = (sm.v[t][lane] - g * kv_col) * sm.b[t];
        float o = 0.0f;
#pragma unroll
        for (int i = 0; i < RPG; ++i) {
            s[i] = fmaf(g, s[i], sm.kn[t][rg * RPG + i] * delta);
            o = fmaf(s[i], sm.qn[t][rg * RPG + i], o);
        }
        sm.red_o[u][rg][lane] = o;
    }
    __syncthreads();
    if (rg == 0) {
        const int u = (T - 1) & 1;
        out[(size_t) (T - 1) * value_dim] = (sm.red_o[u][0][lane] + sm.red_o[u][1][lane] + sm.red_o[u][2][lane] + sm.red_o[u][3][lane]) *
                                            rsqrtf((float) S);
    }
    if (a.single_in_place && T == 1) {   // this block's slice of the state after the row, where it was read
        float* sb = const_cast<float*>(base);
#pragma unroll
        for (int i = 0; i < RPG; ++i) sb[i * row_stride] = s[i];
    }
}

// alpha and beta of every (row, value head) of a window, ab_pair's sums: a block a head, a warp a row
template<int NJ>
__global__ void __launch_bounds__(128) gates_kernel(const DecRecArgs a, int n_tok, float* gates) {
    __shared__ uint4 wab[2][32 * NJ];
    const int gh = blockIdx.x, lane = threadIdx.x % 32, t = blockIdx.y * 4 + threadIdx.x / 32;
    for (int i = threadIdx.x; i < 2 * 32 * NJ; i += 128) {
        const int r = i / (32 * NJ), k = i % (32 * NJ);
        wab[r][k] = reinterpret_cast<const uint4*>((r ? a.w_beta : a.w_alpha) + (size_t) gh * a.n_embd)[k];
    }
    const float dt = a.dt[gh], sa = a.ssm_a[gh];
    pdl_wait();
    __syncthreads();
    if (t >= n_tok) return;
    float al, be;
    ab_pair<NJ>(a, wab, t, lane, dt, sa, al, be);
    if (lane == 0) { gates[(size_t) t * a.h_v + gh] = al; gates[((size_t) n_tok + t) * a.h_v + gh] = be; }
}

// one warp per (token, value head): the head's four 32-value sums of squares in rank order, then norm_q8 per rank
__global__ void __launch_bounds__(128) rec_norm_kernel(const DecRecArgs a, int T) {
    if (a.early_trigger) pdl_launch_dependents();   // the out projection may stage its weights
    pdl_wait();
    const int w = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32;
    const int nvl = a.nk > 0 ? a.nk * (a.h_v / a.h_k) : a.h_v;
    if (w >= T * nvl) return;
    const int t = w / nvl, head = w % nvl;
    const size_t base = (size_t) t * S * nvl + head * S + lane;
    float oc[4], q[4];
#pragma unroll
    for (int r = 0; r < 4; ++r) oc[r] = a.o[base + 32 * r];
#pragma unroll
    for (int r = 0; r < 4; ++r) q[r] = sq32(oc[r]);
    const float ss = q[0] + q[1] + q[2] + q[3];
#pragma unroll
    for (int r = 0; r < 4; ++r)
        norm_q8(a, t, head, nvl, r, lane, oc[r], ss, a.gamma[32 * r + lane], a.z[base + 32 * r]);
}

}  // namespace

#ifndef FZ_DEV_ONLY   // host side: another translation unit (the mid chain) takes only the device code
// the launch's value heads under the head map; -1 when the map is out of range
static int mapped_heads(const DecRecArgs& a) {
    if (a.nk == 0) return a.h_v;
    if (a.nk < 0 || a.k0 < 0 || a.k0 + a.nk > a.h_k) return -1;
    return a.nk * (a.h_v / a.h_k);
}

bool dec_gdn_rec_supported(int n_embd) { return n_embd == 2048 || n_embd == 2560 || n_embd == 5120; }

// the kernel for a block width: NJ = n_embd / 256
template<template<int, int> class K, int NJ, class L>
static void by_rows(int max_t, L launch) {
    if (max_t <= 2) launch(K<2, NJ>::f); else if (max_t <= 4) launch(K<4, NJ>::f); else if (max_t <= 8) launch(K<8, NJ>::f);
    else launch(K<16, NJ>::f);
}
template<template<int, int> class K, class L>
static void by_width(int n_embd, int max_t, L launch) {
    if (n_embd == 5120) by_rows<K, 20>(max_t, launch);
    else if (n_embd == 2048) by_rows<K, 8>(max_t, launch);
    else by_rows<K, 10>(max_t, launch);
}
static void check_gdn(cudaError_t status, const char* op) {
    if (status != cudaSuccess) { basalt::log::error("basalt", "%s: %s", op, cudaGetErrorString(status)); std::exit(1); }
}
#if !DM_REC_NO_CLUSTERS
template<int MAXT, int NJ> struct RecK { static constexpr auto f = rec_kernel<MAXT, NJ>; };
template<int MAXT, int NJ> struct PairK { static constexpr auto f = rec_pair_kernel<MAXT, NJ, false>; };
template<int MAXT, int NJ> struct PairTreeK { static constexpr auto f = rec_pair_kernel<MAXT, NJ, true>; };
template<int MAXT, int NJ> struct SegK { static constexpr auto f = rec_seg_kernel<MAXT, NJ>; };
#endif
template<int MAXT, int NJ> struct SplitK { static constexpr auto f = rec_split_kernel<MAXT, NJ>; };

// Pair 48 heads into one wave on 48..95 SMs, except when collecting per-block timestamps.
[[maybe_unused]] static bool pair_heads() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) return false;
    static thread_local int previous = -1, sms = 0;
    if (dev != previous) {
        if (cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess) return false;
        previous = dev;
    }
    return sms >= 48 && sms < 96;
}

#if !DM_REC_NO_CLUSTERS
template<int NJ>
static void launch_tree32(const DecRecArgs& a, int n_tok, dim3 grid, dim3 block, cudaStream_t s) {
    constexpr size_t smem = sizeof(RecSmem<NJ, 32>);
    static thread_local int previous = -1;   // the opt-in is per device and kernel
    int dev;
    check_gdn(cudaGetDevice(&dev), "dec_gdn_rec");
    if (dev != previous) {
        check_gdn(cudaFuncSetAttribute(rec_tree32_kernel<NJ>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem), "dec_gdn_rec");
        previous = dev;
    }
    launch_pdl(rec_tree32_kernel<NJ>, grid, block, smem, s, a, n_tok);
}
#endif

void dec_gdn_rec(const DecRecArgs& a, int n_tok, void* stream) {
#if !DM_REC_NO_CLUSTERS
    if (n_tok < 1 || n_tok > kRecBlockRows || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 || mapped_heads(a) < 1) {
        basalt::log::error("basalt", "dec_gdn_rec: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) (mapped_heads(a) * 4)), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    if (n_tok > kSegMaxT) {
        if (a.n_embd == 2048) launch_tree32<8>(a, n_tok, grid, block, s);
        else if (a.n_embd == 2560) launch_tree32<10>(a, n_tok, grid, block, s);
        else launch_tree32<20>(a, n_tok, grid, block, s);
    } else if (a.n_embd == 5120 && mapped_heads(a) == 48 && !a.stamps && pair_heads()) {
        const auto launch = [&](auto k) { launch_pdl(k, dim3(grid.x / 2), dim3(2 * S), 0, s, a, n_tok); };
        if (a.tree_parent) by_rows<PairTreeK, 20>(n_tok, launch);
        else by_rows<PairK, 20>(n_tok, launch);
    } else {
        by_width<RecK>(a.n_embd, n_tok, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, n_tok); });
    }
    check_gdn(cudaGetLastError(), "dec_gdn_rec");
#else
    (void) a; (void) n_tok; (void) stream;
    basalt::log::error("basalt", "dec_gdn_rec requires sm_90+ thread-block clusters");
    std::exit(1);
#endif
}

void dec_gdn_rec_seg(const DecRecArgs& a, const SegRow* rows, size_t state_off, int n_rows, int max_n, void* stream,
                     const SegDst* dst, size_t off_c, size_t off_hv) {
#if !DM_REC_NO_CLUSTERS
    if (n_rows < 1 || max_n < 1 || max_n > kSegMaxT || !rows || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 ||
        a.h_v % a.h_k != 0 || a.nk != 0) {
        basalt::log::error("basalt", "dec_gdn_rec_seg: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) (a.h_v * 4), (unsigned) n_rows), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    by_width<SegK>(a.n_embd, max_n, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, rows, state_off, dst, off_c, off_hv); });
    check_gdn(cudaGetLastError(), "dec_gdn_rec_seg");
#else
    (void) a; (void) rows; (void) state_off; (void) n_rows; (void) max_n; (void) stream; (void) dst; (void) off_c; (void) off_hv;
    basalt::log::error("basalt", "dec_gdn_rec_seg requires sm_90+ thread-block clusters");
    std::exit(1);
#endif
}

void dec_gdn_gates(const DecRecArgs& a, int n_tok, float* gates, void* stream) {
    if (n_tok < 1 || n_tok > kDecBatchRows || !gates || !dec_gdn_rec_supported(a.n_embd) || a.h_v < 1) {
        basalt::log::error("basalt", "dec_gdn_gates: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) a.h_v, (unsigned) ((n_tok + 3) / 4));
    const cudaStream_t s = (cudaStream_t) stream;
    if (a.n_embd == 5120) launch_pdl(gates_kernel<20>, grid, dim3(128), 0, s, a, n_tok, gates);
    else if (a.n_embd == 2048) launch_pdl(gates_kernel<8>, grid, dim3(128), 0, s, a, n_tok, gates);
    else launch_pdl(gates_kernel<10>, grid, dim3(128), 0, s, a, n_tok, gates);
    check_gdn(cudaGetLastError(), "dec_gdn_gates");
}

void dec_gdn_rec_seg_split(const DecRecArgs& a, const SegRow* rows, size_t state_off, int n_rows, int max_n, int n_tok,
                           void* stream, const SegDst* dst, size_t off_c, size_t off_hv, const float* gates, bool with_norm) {
    if (n_rows < 1 || max_n < 1 || max_n > kSegMaxT || n_tok < 1 || n_tok > kDecBatchRows || !rows || !a.o || !gates ||
        !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 || a.nk != 0) {
        basalt::log::error("basalt", "dec_gdn_rec_seg_split: invalid arguments");
        std::exit(1);
    }
    const cudaStream_t s = (cudaStream_t) stream;
    const auto launch = [&](auto conv, auto rec) {
        launch_pdl(conv, dim3((unsigned) (a.h_k + a.h_v), (unsigned) n_rows), dim3(S), 0, s, a, rows, state_off, dst, off_c, off_hv,
                   gates, n_tok);
        launch_pdl(rec, dim3((unsigned) (a.h_v * 4), (unsigned) n_rows), dim3(S), 0, s, a, rows, state_off, dst, off_c, off_hv, gates,
                   n_tok);
    };
    if (max_n <= 2) launch(seg_conv_kernel<2>, rec_split_seg_kernel<2>);
    else if (max_n <= 4) launch(seg_conv_kernel<4>, rec_split_seg_kernel<4>);
    else if (max_n <= 8) launch(seg_conv_kernel<8>, rec_split_seg_kernel<8>);
    else launch(seg_conv_kernel<16>, rec_split_seg_kernel<16>);
    check_gdn(cudaGetLastError(), "dec_gdn_rec_seg_split");
    if (with_norm) dec_gdn_rec_norm(a, n_tok, stream);
}

void dec_gdn_rec_split(const DecRecArgs& a, int n_tok, void* stream) {
    const bool wide_dense = a.n_embd == 5120 && n_tok <= 32;
    if (n_tok < 1 || (n_tok > kSegMaxT && !wide_dense) || !dec_gdn_rec_supported(a.n_embd) || a.h_k <= 0 || a.h_v % a.h_k != 0 || !a.o ||
        mapped_heads(a) < 1) {
        basalt::log::error("basalt", "dec_gdn_rec_split: invalid arguments");
        std::exit(1);
    }
    const dim3 grid((unsigned) (mapped_heads(a) * 4)), block(S);
    const cudaStream_t s = (cudaStream_t) stream;
    if (n_tok > 16 && a.n_embd == 5120) {
        constexpr size_t smem = sizeof(RecSmem<20, 32, true>);
        static bool attr_set = false;
        if (!attr_set) {
            cudaFuncSetAttribute(rec_tree32_split_kernel<20>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) smem);
            attr_set = true;
        }
        launch_pdl(rec_tree32_split_kernel<20>, grid, block, smem, s, a, n_tok);
    } else {
        by_width<SplitK>(a.n_embd, n_tok, [&](auto k) { launch_pdl(k, grid, block, 0, s, a, n_tok); });
    }
    check_gdn(cudaGetLastError(), "dec_gdn_rec_split");
}

void dec_gdn_rec_norm(const DecRecArgs& a, int n_tok, void* stream) {
    const unsigned blocks = (unsigned) ((n_tok * mapped_heads(a) + 3) / 4);
    launch_pdl(rec_norm_kernel, dim3(blocks), dim3(128), 0, (cudaStream_t) stream, a, n_tok);
    check_gdn(cudaGetLastError(), "dec_gdn_rec_norm");
}

#endif
}  // namespace basalt::kernels
