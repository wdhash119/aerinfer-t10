// SPDX-License-Identifier: MIT
// provenance: shale (VecSzn / PolyStrata) engine/src/kernels/cuda/lmhead_prune_sm75.cu @ a8dc9f388181be32e863747226e333b640d8c99a
// 移植说明（w-kernel）：namespace strata::kernels -> pt10::kernels；Likeliest -> pt10::kernels::Likeliest；
// 入口 lmhead_prune_sm75_enabled -> lmhead_prune_sm75_available、picks 返回 bool；Q6KSoATile32 布局定义内联于此
// （源自 shale engine/include/strata/kernels/dense_soa_sm75.hpp @ a8dc9f3，MIT）；is_soa 路径保留但 v0 未启用；
// 其余内核与阶段流程保持上游语义。
#include "kernels.hpp"

#include "q8_1_finite.hpp"


#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace pt10::kernels {
// 布局定义来自 shale dense_soa_sm75.hpp @ a8dc9f3（MIT），仅 is_soa=true 路径使用；v0 不启用。
struct alignas(16) Q6KSoATile32 {
    uint4    ql[8][32];
    uint2    qh[8][32];
    uint4    sc[32];
    uint16_t d[32];
};
static_assert(sizeof(Q6KSoATile32) == 32 * 210, "Q6KSoATile32 must have 0 B padding");
}  // namespace pt10::kernels

namespace pt10::kernels {
namespace {

struct Q81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36);

// CTA-Tile-Major Plane A (16 rows x 256 weights = 1856 B = 116 x uint4, 100% 16B aligned).
// For V=248,320 (15,520 tiles) x 8 superblocks: 219.77 MiB total.
// Original Q6_K output.weight stays 100% untouched for exact Stage-2 evaluation & temperature > 0 fallback!
struct alignas(16) PlaneATileSB {
    uint32_t hi3[8][16][3];
    int8_t sc[16][16];
    half2 d_err[16];
};
static_assert(sizeof(PlaneATileSB) == 1856);

struct PackedActSB {
    uint4 xq4[8][8][2];
    float dx[8][8];
};

constexpr int kMaxTok = 8;
constexpr int kMaxSurv = 65536;

struct PruneWorkspace {
    uint64_t seed_packed[kMaxTok];
    uint64_t pick_packed[kMaxTok];
    float tau[kMaxTok];
    float h_blk_norm[kMaxTok][8];
    uint32_t surv_cnt[kMaxTok];
    uint32_t overflow[kMaxTok];
};

__device__ __forceinline__ uint32_t f32_to_ordered_u32(float f) {
    uint32_t u = __float_as_uint(f);
    return u ^ ((u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u);
}

__device__ __forceinline__ uint64_t pack_pick_max(float val, int32_t row) {
    // Larger val wins; on exact tie, smaller row wins (identical to likeliest_kernel).
    return ((uint64_t) f32_to_ordered_u32(val) << 32) | (uint64_t) (0xFFFFFFFFu - (uint32_t) row);
}

__device__ __forceinline__ float ld_fp16_b2(const uint8_t* p) {
    return __half2float(__ushort_as_half(__ldg(reinterpret_cast<const uint16_t*>(p))));
}

__device__ __forceinline__ uint32_t ld32_b2(const uint8_t* p) {
    const uint16_t* p16 = reinterpret_cast<const uint16_t*>(p);
    return (uint32_t) __ldg(p16) | ((uint32_t) __ldg(p16 + 1) << 16);
}

__device__ __forceinline__ void pack32_3bit_warp(uint32_t v, int lane, uint32_t& u0, uint32_t& u1, uint32_t& u2) {
    uint32_t c0 = 0, c1 = 0, c2 = 0;
    const int grp = lane >> 2, bs = (lane & 3) * 8;
    if (grp == 0)      c0 = (v & 7u) << bs;
    else if (grp == 1) c0 = (v & 7u) << (bs + 3);
    else if (grp == 2) c1 = (v & 7u) << bs;
    else if (grp == 3) c1 = (v & 7u) << (bs + 3);
    else if (grp == 4) c2 = (v & 7u) << bs;
    else if (grp == 5) c2 = (v & 7u) << (bs + 3);
    else if (grp == 6) { c0 = (v & 3u) << (bs + 6); c2 = ((v >> 2) & 1u) << (bs + 6); }
    else               { c1 = (v & 3u) << (bs + 6); c2 = ((v >> 2) & 1u) << (bs + 7); }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        c0 |= __shfl_xor_sync(0xffffffffu, c0, o);
        c1 |= __shfl_xor_sync(0xffffffffu, c1, o);
        c2 |= __shfl_xor_sync(0xffffffffu, c2, o);
    }
    u0 = c0; u1 = c1; u2 = c2;
}

__device__ __forceinline__ uint32_t unpack4_3bit_half0(uint32_t u_sel, int sh0) {
    return (u_sel >> sh0) & 0x07070707u;
}

__device__ __forceinline__ uint32_t unpack4_3bit_half1(uint32_t u_sel1, uint32_t u2, int tig, int sh0) {
    if (tig < 2) return (u2 >> sh0) & 0x07070707u;
    return ((u_sel1 >> 6) & 0x03030303u) | ((u2 >> (tig + 2)) & 0x04040404u);
}

__device__ __forceinline__ void mma_s8_m8n8k16_pair(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a0), "r"(b0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0, %1}, {%2}, {%3}, {%0, %1};\n"
                 : "+r"(d[2]), "+r"(d[3]) : "r"(a1), "r"(b0));
#endif
}

// One-time load-time GPU index builder: reads Q6_K output.weight read-only, writes PlaneA (219.77 MiB).
__global__ void __launch_bounds__(256) lmhead_build_planeA_q6k_kernel(
    const uint8_t* __restrict__ q6k, PlaneATileSB* __restrict__ planeA, int n_out, int n_sb) {
    const int row = blockIdx.x;
    if (row >= n_out) return;
    const int sb = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (sb >= n_sb) return;
    const int tile = row >> 4, lr = row & 15;
    const uint8_t* blk = q6k + ((size_t) row * n_sb + sb) * 210u;
    const float d = ld_fp16_b2(blk + 208);
    const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192);
    PlaneATileSB* dstA = planeA + (size_t) tile * n_sb + sb;
    if (lane < 16) dstA->sc[lr][lane] = sc_p[lane];
    float err_sq = 0.0f;
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const int n = g >> 2, qid = g & 3;
        const int ql_off = 64 * n + ((qid & 1) ? 32 : 0);
        const uint8_t ql_b = blk[ql_off + lane], qh_b = blk[128 + 32 * n + lane];
        const int q = ((qid < 2) ? (ql_b & 0xF) : (ql_b >> 4)) | (((qh_b >> (2 * qid)) & 3) << 4);
        const uint32_t hi3 = (uint32_t) (q >> 3), lo3 = (uint32_t) (q & 7);
        uint32_t h0, h1, h2;
        pack32_3bit_warp(hi3, lane, h0, h1, h2);
        if (lane == 0) {
            dstA->hi3[g][lr][0] = h0; dstA->hi3[g][lr][1] = h1; dstA->hi3[g][lr][2] = h2;
        }
        const float rf = d * (float) sc_p[g * 2 + (lane >> 4)] * (float) ((int) lo3 - 4);
        err_sq += rf * rf;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) err_sq += __shfl_xor_sync(0xffffffffu, err_sq, o);
    if (lane == 0) {
        dstA->d_err[lr] = make_half2(__float2half_rn(d), __float2half_ru(sqrtf(err_sq) * 1.002f + 1e-5f));
    }
}

// Stage 0: Bit-identical Q8_1 quantization (matches native_quantize_q8_1_kernel via q8_1_finite.hpp)
// + L1-friendly PackedActSB + exact per-superblock L2 norm on quantized x_q8 + workspace reset.
__global__ void __launch_bounds__(256) lmhead_stage0_quant_pack_sm75_kernel(
    const float* __restrict__ x, Q81Block* __restrict__ xq, PackedActSB* __restrict__ pact,
    PruneWorkspace* __restrict__ ws, int T, int n_sb) {
    const int tk = blockIdx.x, tid = threadIdx.x;
    if (tk == 0 && tid < kMaxTok) {
        ws->seed_packed[tid] = 0ull;
        ws->pick_packed[tid] = 0ull;
        ws->tau[tid] = -1e30f;
        ws->surv_cnt[tid] = 0u;
        ws->overflow[tid] = 0u;
    }
    const int sb = tid >> 5, lane = tid & 31;
    if (sb >= n_sb) return;
    if (tk >= T) {
        if (tk < kMaxTok) {
#pragma unroll
            for (int b = 0; b < 8; ++b) {
                if (lane < 2) pact[sb].xq4[b][tk][lane] = make_uint4(0, 0, 0, 0);
                if (lane == 0) pact[sb].dx[b][tk] = 0.0f;
            }
            if (lane == 0) ws->h_blk_norm[tk][sb] = 0.0f;
        }
        return;
    }
    float sb_sq = 0.0f;
#pragma unroll
    for (int b = 0; b < 8; ++b) {
        const int blk_idx = sb * 8 + b;
        const float xi = x[(size_t) tk * (n_sb * 256) + blk_idx * 32 + lane];
        float amax = fabsf(xi), sum = xi;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d = q8_1_finite(amax / 127.0f);
        const int8_t q = q8_1_quant(xi, d, amax);
        const half2 ds = q8_1_ds(d, sum);
        Q81Block* dst = xq + (size_t) tk * (n_sb * 8) + blk_idx;
        dst->qs[lane] = q;
        if (lane == 0) dst->ds = ds;
        reinterpret_cast<int8_t*>(pact[sb].xq4[b][tk])[lane] = q;
        const float dx_exact = __low2float(ds);
        if (lane == 0) pact[sb].dx[b][tk] = dx_exact;
        const float xv = dx_exact * (float) q;
        sb_sq += xv * xv;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) sb_sq += __shfl_xor_sync(0xffffffffu, sb_sq, o);
    if (lane == 0) ws->h_blk_norm[tk][sb] = sqrtf(sb_sq) * 1.0005f + 1e-5f;
}

// Stage 1: Software-pipelined 128-th (8 blk/SM) m8n8k16 INT8 TC coarse scan over PlaneA (219.77 MiB).
// Writes ONLY half ub_tile_out (3.80 MiB, ZERO approx_tile_out write!).
__global__ void __launch_bounds__(128, 8) lmhead_stage1_coarse_scan_sm75_kernel(
    const PlaneATileSB* __restrict__ planeA,
    const PackedActSB* __restrict__ pact,
    PruneWorkspace* __restrict__ ws,
    half* __restrict__ ub_tile_out,
    int n_out, int n_sb, int T) {
    const int tile = blockIdx.x, r_base = tile * 16;
    if (r_base >= n_out) return;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int t0 = 2 * tig, t1 = t0 + 1;
    const int u_sel0 = tig >> 1, u_sel1 = tig & 1, sh0 = (tig & 1) * 3;

    __shared__ alignas(16) PlaneATileSB s_t[2];
    __shared__ float s_red[4][8][17];

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float err_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const bool v0 = (r_base + g) < n_out, v1 = (r_base + 8 + g) < n_out;
    const uint4* base_src = reinterpret_cast<const uint4*>(planeA + (size_t) tile * n_sb);

    if (tid < 116) reinterpret_cast<uint4*>(&s_t[0])[tid] = __ldg(base_src + tid);
    __syncthreads();

#pragma unroll 1
    for (int sb = 0; sb < n_sb; ++sb) {
        const int cur = sb & 1, nxt = cur ^ 1;
        uint4 pref;
        if (sb + 1 < n_sb && tid < 116) pref = __ldg(base_src + (size_t) (sb + 1) * 116u + tid);

        const PlaneATileSB& st = s_t[cur];
        const float d0_all = v0 ? (__low2float(st.d_err[g]) * 4.0f) : 0.0f;
        const float d1_all = v1 ? (__low2float(st.d_err[8 + g]) * 4.0f) : 0.0f;

        if (warp == 0) {
            const float e0 = v0 ? __high2float(st.d_err[g]) : 0.0f;
            const float e1 = v1 ? __high2float(st.d_err[8 + g]) : 0.0f;
            const float hn0 = __ldg(&ws->h_blk_norm[t0][sb]);
            const float hn1 = __ldg(&ws->h_blk_norm[t1][sb]);
            err_acc[0] = fmaf(e0, hn0, err_acc[0]); err_acc[1] = fmaf(e0, hn1, err_acc[1]);
            err_acc[2] = fmaf(e1, hn0, err_acc[2]); err_acc[3] = fmaf(e1, hn1, err_acc[3]);
        }

        const PackedActSB& pa = pact[sb];
#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int b = warp + s * 4;
            const uint32_t h0_s0 = st.hi3[b][g][u_sel0], h0_s1 = st.hi3[b][g][u_sel1], h0_2 = st.hi3[b][g][2];
            const uint32_t h1_s0 = st.hi3[b][8 + g][u_sel0], h1_s1 = st.hi3[b][8 + g][u_sel1], h1_2 = st.hi3[b][8 + g][2];
            const float dx0 = __ldg(&pa.dx[b][t0]), dx1 = __ldg(&pa.dx[b][t1]);
            const uint32_t* xq32 = reinterpret_cast<const uint32_t*>(pa.xq4[b][g]);

            {
                const uint32_t a0 = __vsub4(unpack4_3bit_half0(h0_s0, sh0) << 1, 0x07070707u);
                const uint32_t a1 = __vsub4(unpack4_3bit_half0(h1_s0, sh0) << 1, 0x07070707u);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m8n8k16_pair(d, a0, a1, __ldg(xq32 + tig));
                const float dw0 = v0 ? (d0_all * (float) st.sc[g][b * 2]) : 0.0f;
                const float dw1 = v1 ? (d1_all * (float) st.sc[8 + g][b * 2]) : 0.0f;
                acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]); acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]); acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
            }
            {
                const uint32_t a0 = __vsub4(unpack4_3bit_half1(h0_s1, h0_2, tig, sh0) << 1, 0x07070707u);
                const uint32_t a1 = __vsub4(unpack4_3bit_half1(h1_s1, h1_2, tig, sh0) << 1, 0x07070707u);
                int32_t d[4] = {0, 0, 0, 0};
                mma_s8_m8n8k16_pair(d, a0, a1, __ldg(xq32 + 4 + tig));
                const float dw0 = v0 ? (d0_all * (float) st.sc[g][b * 2 + 1]) : 0.0f;
                const float dw1 = v1 ? (d1_all * (float) st.sc[8 + g][b * 2 + 1]) : 0.0f;
                acc[0] = fmaf(dw0 * dx0, (float) d[0], acc[0]); acc[1] = fmaf(dw0 * dx1, (float) d[1], acc[1]);
                acc[2] = fmaf(dw1 * dx0, (float) d[2], acc[2]); acc[3] = fmaf(dw1 * dx1, (float) d[3], acc[3]);
            }
        }
        if (sb + 1 < n_sb && tid < 116) reinterpret_cast<uint4*>(&s_t[nxt])[tid] = pref;
        __syncthreads();
    }

    s_red[warp][t0][g] = acc[0]; s_red[warp][t1][g] = acc[1];
    s_red[warp][t0][8 + g] = acc[2]; s_red[warp][t1][8 + g] = acc[3];
    float* s_err = reinterpret_cast<float*>(&s_t[0]);
    if (warp == 0) {
        s_err[t0 * 16 + g] = err_acc[0]; s_err[t1 * 16 + g] = err_acc[1];
        s_err[t0 * 16 + 8 + g] = err_acc[2]; s_err[t1 * 16 + 8 + g] = err_acc[3];
    }
    __syncthreads();

    const int tk = tid >> 4, lr = tid & 15;
    if (tk < T) {
        const int r = r_base + lr;
        float ap = -1e30f;
        half ub_h = __float2half_rn(-60000.0f);
        if (r < n_out) {
            ap = s_red[0][tk][lr] + s_red[1][tk][lr] + s_red[2][tk][lr] + s_red[3][tk][lr];
            ub_h = __float2half_ru(ap + s_err[tk * 16 + lr] + 1e-3f);
        }
        ub_tile_out[((size_t) tile * T + tk) * 16u + lr] = ub_h;

        uint64_t my_pk = (r < n_out) ? pack_pick_max(ap, r) : 0ull;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            uint64_t oth = __shfl_xor_sync(0xffffffffu, my_pk, o);
            if (oth > my_pk) my_pk = oth;
        }
        if (lr == 0 && my_pk > ws->seed_packed[tk]) {
            atomicMax(reinterpret_cast<unsigned long long*>(&ws->seed_packed[tk]), (unsigned long long) my_pk);
        }
    }
}

// 0-ULP EXACT Q6_K row evaluator matching dense_i8_tc_decode_sm75_kernel<Q6_K> reduction order BIT-FOR-BIT!
// Supports both untouched AoS Q6_K (IS_SOA=false) and Q6KSoATile32 (IS_SOA=true, Arch 5A, 0 B padding).
// 32 lanes = 4 groups (w = lane>>3 in 0..3) x 2 halves (half16 = (lane>>2)&1) x 4 lanes (tig = lane&3).
template <bool IS_SOA>
__device__ __forceinline__ float exact_q6k_row_dot_0ulp_warp(
    const uint8_t* __restrict__ q6k, const Q81Block* __restrict__ xq, int r, int tk, int n_sb, int lane) {
    const int w = lane >> 3;           // 0..3 (matches warp 0..3 in dense_i8_tc_decode_sm75_kernel!)
    const int half16 = (lane >> 2) & 1; // 0..1
    const int tig = lane & 3;          // 0..3 (4 bytes per lane -> 16 weights across 4 lanes)
    const int l0 = half16 * 16;

    const Q81Block* x_row = xq + (size_t) tk * (size_t) n_sb * 8u;
    float acc_w = 0.0f;

#pragma unroll 1
    for (int sb = 0; sb < n_sb; ++sb) {
        const Q81Block* x_sb = x_row + sb * 8;
        if constexpr (!IS_SOA) {
            const uint8_t* blk = q6k + ((size_t) r * (size_t) n_sb + (size_t) sb) * 210u;
            const float d_all = ld_fp16_b2(blk + 208);
            const int8_t* sc_p = reinterpret_cast<const int8_t*>(blk + 192);
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int b = w + pass * 4;
                const int n = pass;
                const int qid = w;
                const int ql_off = 64 * n + ((qid & 1) ? 32 : 0);

                const uint32_t qh = ld32_b2(blk + 128 + 32 * n + l0 + tig * 4);
                const uint32_t src = ld32_b2(blk + ql_off + l0 + tig * 4);
                const uint32_t lo = (qid < 2) ? (src & 0x0F0F0F0Fu) : ((src >> 4) & 0x0F0F0F0Fu);
                const uint32_t a = __vsub4(lo | (((qh >> (2 * qid)) & 0x03030303u) << 4), 0x20202020u);

                const Q81Block* xb = x_sb + b;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb->qs + l0 + tig * 4);
                int dot = __dp4a((int) a, (int) b0, 0);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);

                const int dot_h1 = __shfl_xor_sync(0xffffffffu, dot, 4);
                if (half16 == 0 && tig == 0) {
                    const float dx = __low2float(xb->ds);
                    const float dw0 = d_all * (float) sc_p[2 * b + 0];
                    const float dw1 = d_all * (float) sc_p[2 * b + 1];
                    acc_w = fmaf(dw0 * dx, (float) dot, acc_w);
                    acc_w = fmaf(dw1 * dx, (float) dot_h1, acc_w);
                }
            }
        } else {
            const int rt = r >> 5;
            const int lr = r & 31;
            const Q6KSoATile32& tile = reinterpret_cast<const Q6KSoATile32*>(q6k)[(size_t) rt * (size_t) n_sb + (size_t) sb];
            const uint16_t d_bits = tile.d[lr];
            const float d_all = __half2float(*reinterpret_cast<const half*>(&d_bits));
            const uint4 sc_vec = tile.sc[lr];
            const int g = half16 * 4 + tig;
#pragma unroll
            for (int pass = 0; pass < 2; ++pass) {
                const int b = w + pass * 4;
                const uint4 ql = tile.ql[b][lr];
                const uint2 qh = tile.qh[b][lr];
                const uint32_t uw = (g < 2) ? ql.x : ((g < 4) ? ql.y : ((g < 6) ? ql.z : ql.w));
                const uint32_t lo = (g & 1) ? ((uw >> 4) & 0x0F0F0F0Fu) : (uw & 0x0F0F0F0Fu);
                const uint32_t hw = (half16 == 0) ? qh.x : qh.y;
                const uint32_t hi = ((hw >> (2 * tig)) & 0x03030303u) << 4;
                const uint32_t a = __vsub4(lo | hi, 0x20202020u);

                const Q81Block* xb = x_sb + b;
                const uint32_t b0 = *reinterpret_cast<const uint32_t*>(xb->qs + l0 + tig * 4);
                int dot = __dp4a((int) a, (int) b0, 0);
                dot += __shfl_xor_sync(0xffffffffu, dot, 1);
                dot += __shfl_xor_sync(0xffffffffu, dot, 2);

                const int dot_h1 = __shfl_xor_sync(0xffffffffu, dot, 4);
                if (half16 == 0 && tig == 0) {
                    const uint32_t scw = (b < 2) ? sc_vec.x : ((b < 4) ? sc_vec.y : ((b < 6) ? sc_vec.z : sc_vec.w));
                    const int sh = (b & 1) ? 16 : 0;
                    const float dx = __low2float(xb->ds);
                    const float dw0 = d_all * (float) (int8_t) ((scw >> (sh + 0)) & 0xFFu);
                    const float dw1 = d_all * (float) (int8_t) ((scw >> (sh + 8)) & 0xFFu);
                    acc_w = fmaf(dw0 * dx, (float) dot, acc_w);
                    acc_w = fmaf(dw1 * dx, (float) dot_h1, acc_w);
                }
            }
        }
    }
    // Exact final reduction order: s_red[0] + s_red[1] + s_red[2] + s_red[3]
    const float s0 = __shfl_sync(0xffffffffu, acc_w, 0);
    const float s1 = __shfl_sync(0xffffffffu, acc_w, 8);
    const float s2 = __shfl_sync(0xffffffffu, acc_w, 16);
    const float s3 = __shfl_sync(0xffffffffu, acc_w, 24);
    return s0 + s1 + s2 + s3;
}

template <bool IS_SOA>
__global__ void __launch_bounds__(256) lmhead_stage1b_exact_seed_sm75_kernel(
    const uint8_t* __restrict__ q6k_orig, const Q81Block* __restrict__ xq,
    PruneWorkspace* __restrict__ ws, int n_sb, int T) {
    const int tk = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (tk >= T) return;
    const int r_seed = (int) (0xFFFFFFFFu - (uint32_t) (ws->seed_packed[tk] & 0xFFFFFFFFull));
    const float exact_v = exact_q6k_row_dot_0ulp_warp<IS_SOA>(q6k_orig, xq, r_seed, tk, n_sb, lane);
    if (lane == 0) {
        ws->tau[tk] = exact_v;
        ws->pick_packed[tk] = pack_pick_max(exact_v, r_seed);
    }
}

__global__ void __launch_bounds__(256) lmhead_stage1c_filter_sm75_kernel(
    const half* __restrict__ ub_tile_out, PruneWorkspace* __restrict__ ws,
    int32_t* __restrict__ surv_ids, int n_out, int T) {
    const int tk = blockIdx.y;
    if (tk >= T) return;
    const int n_tiles = (n_out + 15) >> 4;
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = gridDim.x * blockDim.x;
    const int lane = threadIdx.x & 31;
    const float tau = ws->tau[tk] - 1e-3f;
    int32_t* out_ids = surv_ids + (size_t) tk * kMaxSurv;

    const int total_h2 = n_tiles * 8;
    for (int idx = tid; idx < total_h2; idx += stride) {
        const int tile = idx >> 3, lr2 = idx & 7;
        const int r0 = tile * 16 + lr2 * 2;
        const half2 v = __ldg(reinterpret_cast<const half2*>(ub_tile_out + ((size_t) tile * T + tk) * 16u) + lr2);
        const bool p0 = (r0 < n_out) && (__low2float(v) >= tau);
        const bool p1 = (r0 + 1 < n_out) && (__high2float(v) >= tau);
        const uint32_t m0 = __ballot_sync(0xffffffffu, p0);
        const uint32_t m1 = __ballot_sync(0xffffffffu, p1);
        const int tot = __popc(m0) + __popc(m1);
        if (tot > 0) {
            uint32_t base = 0;
            if (lane == 0) base = atomicAdd(&ws->surv_cnt[tk], (uint32_t) tot);
            base = __shfl_sync(0xffffffffu, base, 0);
            if (base + (uint32_t) tot > (uint32_t) kMaxSurv) {
                if (lane == 0) ws->overflow[tk] = 1u;
            } else if (p0 || p1) {
                const uint32_t lt = (1u << lane) - 1u;
                int off = __popc(m0 & lt) + __popc(m1 & lt);
                if (p0) out_ids[base + off++] = r0;
                if (p1) out_ids[base + off] = r0 + 1;
            }
        }
    }
}

template <bool IS_SOA>
__global__ void __launch_bounds__(256) lmhead_stage2_exact_survivors_sm75_kernel(
    const uint8_t* __restrict__ q6k_orig, const Q81Block* __restrict__ xq,
    PruneWorkspace* __restrict__ ws, const int32_t* __restrict__ surv_ids,
    int n_out, int n_sb, int T) {
    const int gwarp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int nwarps = (gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;
    for (int tk = 0; tk < T; ++tk) {
        const bool ovf = (ws->overflow[tk] != 0u);
        const int count = ovf ? n_out : (int) ws->surv_cnt[tk];
        const int32_t* ids = surv_ids + (size_t) tk * kMaxSurv;
        uint64_t best = 0ull;
        for (int i = gwarp; i < count; i += nwarps) {
            const int r = ovf ? i : ids[i];
            const float val = exact_q6k_row_dot_0ulp_warp<IS_SOA>(q6k_orig, xq, r, tk, n_sb, lane);
            if (lane == 0) {
                uint64_t pk = pack_pick_max(val, r);
                if (pk > best) best = pk;
            }
        }
        if (lane == 0 && best > ws->pick_packed[tk]) {
            atomicMax(reinterpret_cast<unsigned long long*>(&ws->pick_packed[tk]), (unsigned long long) best);
        }
    }
}

__global__ void lmhead_stage2b_finalize_picks_sm75_kernel(
    const PruneWorkspace* __restrict__ ws, Likeliest* __restrict__ d_picks, int T) {
    const int tk = threadIdx.x;
    if (tk < T) {
        const uint64_t pk = ws->pick_packed[tk];
        d_picks[tk].token = (int32_t) (0xFFFFFFFFu - (uint32_t) (pk & 0xFFFFFFFFull));
        d_picks[tk].prob = 1.0f;
    }
}

static void launch_pruned_picks_raw(LmHeadPruneSm75State* st, const float* h,
                                    Likeliest* d_picks, int T, cudaStream_t cs) {
    lmhead_stage0_quant_pack_sm75_kernel<<<kMaxTok, 256, 0, cs>>>(
        h, (Q81Block*) st->d_xq, (PackedActSB*) st->d_pact, (PruneWorkspace*) st->d_ws, T, st->n_sb);
    lmhead_stage1_coarse_scan_sm75_kernel<<<st->n_tiles, 128, 0, cs>>>(
        (const PlaneATileSB*) st->planeA, (const PackedActSB*) st->d_pact, (PruneWorkspace*) st->d_ws,
        (half*) st->d_ub, st->n_out, st->n_sb, T);
    if (st->is_soa) {
        lmhead_stage1b_exact_seed_sm75_kernel<true><<<1, 256, 0, cs>>>(
            (const uint8_t*) st->q6k_orig, (const Q81Block*) st->d_xq, (PruneWorkspace*) st->d_ws, st->n_sb, T);
    } else {
        lmhead_stage1b_exact_seed_sm75_kernel<false><<<1, 256, 0, cs>>>(
            (const uint8_t*) st->q6k_orig, (const Q81Block*) st->d_xq, (PruneWorkspace*) st->d_ws, st->n_sb, T);
    }
    lmhead_stage1c_filter_sm75_kernel<<<dim3(64, T), 256, 0, cs>>>(
        (const half*) st->d_ub, (PruneWorkspace*) st->d_ws, (int32_t*) st->d_surv, st->n_out, T);
    if (st->is_soa) {
        lmhead_stage2_exact_survivors_sm75_kernel<true><<<256, 256, 0, cs>>>(
            (const uint8_t*) st->q6k_orig, (const Q81Block*) st->d_xq, (PruneWorkspace*) st->d_ws,
            (const int32_t*) st->d_surv, st->n_out, st->n_sb, T);
    } else {
        lmhead_stage2_exact_survivors_sm75_kernel<false><<<256, 256, 0, cs>>>(
            (const uint8_t*) st->q6k_orig, (const Q81Block*) st->d_xq, (PruneWorkspace*) st->d_ws,
            (const int32_t*) st->d_surv, st->n_out, st->n_sb, T);
    }
    lmhead_stage2b_finalize_picks_sm75_kernel<<<1, 32, 0, cs>>>(
        (const PruneWorkspace*) st->d_ws, d_picks, T);
}

}   // namespace

bool lmhead_prune_sm75_available() {
    static const int on = []() -> int {
        const char* v = std::getenv("STRATA_LMHEAD_PRUNE_SM75");
        if (v && v[0] == '0') return 0;
        int dev = 0;
        cudaDeviceProp p{};
        if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&p, dev) != cudaSuccess) return 0;
        return (p.major == 7 && p.minor == 5) ? 1 : 0;
    }();
    return on != 0;
}

bool lmhead_prune_sm75_init(LmHeadPruneSm75State* st, const void* output_q6k, int n_out, int n_in, void* stream) {
    if (!st || !output_q6k || n_in != 2048 || n_out <= 0 || (n_out & 15) != 0) return false;
    const int n_sb = n_in / 256;
    const int n_tiles = (n_out + 15) / 16;
    const size_t pA_b = (size_t) n_tiles * (size_t) n_sb * sizeof(PlaneATileSB);
    const size_t xq_b = (size_t) kMaxTok * (size_t) n_sb * 8u * sizeof(Q81Block);
    const size_t pact_b = (size_t) n_sb * sizeof(PackedActSB);
    const size_t ws_b = sizeof(PruneWorkspace);
    const size_t ub_b = (size_t) n_tiles * (size_t) kMaxTok * 16u * sizeof(half);
    const size_t surv_b = (size_t) kMaxTok * (size_t) kMaxSurv * sizeof(int32_t);

    st->q6k_orig = output_q6k;
    st->n_out = n_out;
    st->n_in = n_in;
    st->n_sb = n_sb;
    st->n_tiles = n_tiles;

    if (cudaMalloc(&st->planeA, pA_b) != cudaSuccess ||
        cudaMalloc(&st->d_xq, xq_b) != cudaSuccess ||
        cudaMalloc(&st->d_pact, pact_b) != cudaSuccess ||
        cudaMalloc(&st->d_ws, ws_b) != cudaSuccess ||
        cudaMalloc(&st->d_ub, ub_b) != cudaSuccess ||
        cudaMalloc(&st->d_surv, surv_b) != cudaSuccess) {
        lmhead_prune_sm75_destroy(st);
        return false;
    }

    cudaStream_t cs = (cudaStream_t) stream;
    lmhead_build_planeA_q6k_kernel<<<n_out, 256, 0, cs>>>(
        (const uint8_t*) st->q6k_orig, (PlaneATileSB*) st->planeA, n_out, n_sb);
    if (cudaStreamSynchronize(cs) != cudaSuccess) {
        lmhead_prune_sm75_destroy(st);
        return false;
    }

    st->ready = true;
    const double tot_mib = (double) (pA_b + xq_b + pact_b + ws_b + ub_b + surv_b) / 1048576.0;
    std::fprintf(stderr,
                 "pt10: sm_75 exact Split-3/3 pruned LM Head ON (0-ULP Stage2 Q6_K, temp==0 only; "
                 "n_out=%d, PlaneA=%.1f MiB, total_index=%.1f MiB; output.weight untouched for temp>0)\n",
                 n_out, (double) pA_b / 1048576.0, tot_mib);
    return true;
}

void lmhead_prune_sm75_set_soa(LmHeadPruneSm75State* st, bool on) {
    if (st) st->is_soa = on;
}

void lmhead_prune_sm75_destroy(LmHeadPruneSm75State* st) {
    if (!st) return;
    for (int i = 0; i < st->n_graphs; ++i) {
        if (st->graphs[i].graph_exec) cudaGraphExecDestroy((cudaGraphExec_t) st->graphs[i].graph_exec);
        st->graphs[i] = {};
    }
    st->n_graphs = 0;
    if (st->planeA) cudaFree(st->planeA);
    if (st->d_xq) cudaFree(st->d_xq);
    if (st->d_pact) cudaFree(st->d_pact);
    if (st->d_ws) cudaFree(st->d_ws);
    if (st->d_ub) cudaFree(st->d_ub);
    if (st->d_surv) cudaFree(st->d_surv);
    *st = {};
}

bool lmhead_prune_sm75_picks(LmHeadPruneSm75State* st, const float* h,
                             Likeliest* d_picks, int T, void* stream) {
    if (!st || !st->ready || !h || !d_picks || T < 1 || T > kMaxTok) return false;
    (void) cudaGetLastError();  // 清除此前遗留错误，避免图捕获探测失败污染返回值
    cudaStream_t cs = (cudaStream_t) stream;
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(cs, &cap) == cudaSuccess && cap != cudaStreamCaptureStatusNone) {
        launch_pruned_picks_raw(st, h, d_picks, T, cs);
        return cudaGetLastError() == cudaSuccess;
    }
    for (int i = 0; i < st->n_graphs; ++i) {
        auto& e = st->graphs[i];
        if (e.T == T && e.h_ptr == h && e.picks_ptr == (void*) d_picks) {
            cudaGraphLaunch((cudaGraphExec_t) e.graph_exec, cs);
            return cudaGetLastError() == cudaSuccess;
        }
    }
    if (st->n_graphs < 16) {
        cudaGraph_t gr = nullptr;
        cudaGraphExec_t ge = nullptr;
        if (cudaStreamBeginCapture(cs, cudaStreamCaptureModeRelaxed) == cudaSuccess) {
            launch_pruned_picks_raw(st, h, d_picks, T, cs);
            if (cudaStreamEndCapture(cs, &gr) == cudaSuccess && gr != nullptr) {
                if (cudaGraphInstantiate(&ge, gr, nullptr, nullptr, 0) == cudaSuccess && ge != nullptr) {
                    cudaGraphDestroy(gr);
                    st->graphs[st->n_graphs++] = {T, h, (void*) d_picks, (void*) ge};
                    cudaGraphLaunch(ge, cs);
                    return cudaGetLastError() == cudaSuccess;
                }
                cudaGraphDestroy(gr);
            }
        }
    }
    (void) cudaGetLastError();
    launch_pruned_picks_raw(st, h, d_picks, T, cs);
    return cudaGetLastError() == cudaSuccess;
}

}   // namespace pt10::kernels
