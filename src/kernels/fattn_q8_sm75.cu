// SPDX-License-Identifier: MIT
// provenance: shale (VecSzn / PolyStrata) engine/src/poly/fattn_q8_sm75.{cu,hpp} @ a8dc9f388181be32e863747226e333b640d8c99a
// 移植范围（w-kernel）：仅 head-dim == 128 的稠密 Q8_0 FlashAttention 路径（FattnDenseParams + helpers + Kernel A
// + launch_dispatch）。head-dim == 256 是照配方重写，放在独立文件 fattn_q8_d256.cu（Apache-2.0），本文件不声明或实例化
// D=256 的移植模板；d64 标 Unsupported；QSA 稀疏路径 v0 未移植（返回 false）。
#include "kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace pt10::kernels {
namespace {

constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLn2   = 0.6931471805599453f;

struct FattnDenseParams {
    const float* Q;
    const int8_t* Kc;
    const uint16_t* Ks;
    const int8_t* Vc;
    const uint16_t* Vs;
    float* O;
    float* ml_out;
    size_t kv_stride;
    size_t sc_stride;
    int q_start_pos;
    int N_q;
    int N_kv;
    int n_head;
    int kv_heads;
    float scale_log2e;
    int ring_mask;
    bool whole;
};

__device__ __forceinline__ void mma_m16n8k8_f32_f16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t b0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(b0));
#endif
}

__device__ __forceinline__ void ldmatrix_x2_b16(
    uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
        : "=r"(r0), "=r"(r1)
        : "r"(addr));
#endif
}

__device__ __forceinline__ void ldmatrix_x4_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#endif
}

__device__ __forceinline__ void ldmatrix_x4_trans_b16(
    uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
        : "r"(addr));
#endif
}

// Zero-I2F unpack of 4 signed int8 in uint32_t w -> two __half2 scaled by hoisted Q8_0 block scale sc2.
// Proof: u = w ^ 0x80808080 = x + 128; 0x6400 | u = 1024.0h + (x + 128) = 1152.0h + x;
// adding -1152.0h (0xE480) yields exact (half)x for all x in [-128, 127], then HMUL2 by sc2.
__device__ __forceinline__ void unpack_i8x4_scaled_f16x2(
    uint32_t w, __half2 sc2, __half2& out01, __half2& out23) {
    const uint32_t u = w ^ 0x80808080u;
    const uint32_t raw01 = __byte_perm(u, 0x6400u, 0x5150);
    const uint32_t raw23 = __byte_perm(u, 0x6400u, 0x5352);
    const uint32_t neg1152_bits = 0xE480E480u;
    const __half2 neg1152 = *reinterpret_cast<const __half2*>(&neg1152_bits);
    const __half2 h01 = __hadd2(*reinterpret_cast<const __half2*>(&raw01), neg1152);
    const __half2 h23 = __hadd2(*reinterpret_cast<const __half2*>(&raw23), neg1152);
    out01 = __hmul2(h01, sc2);
    out23 = __hmul2(h23, sc2);
}

__device__ __forceinline__ uint32_t pack_f2_to_h2(float a, float b) {
    __half2 h = __float22half2_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&h);
}

template <int D, int Bc, int NT>
__device__ __forceinline__ void load_q8_dense_tile_to_f16_smem(
    const int8_t* __restrict__ codes, const uint16_t* __restrict__ scales,
    size_t kv_stride, size_t sc_stride, int kv_h, int ring_mask,
    int k0, int N_kv, __half* __restrict__ s_dst, int tid) {
    constexpr int SB    = D / 32;
    constexpr int N_U4  = D / 16;
    constexpr int TOTAL = Bc * N_U4;
    for (int idx = tid; idx < TOTAL; idx += NT) {
        const int kl   = idx / N_U4;
        const int d16  = idx % N_U4;
        const int gk   = k0 + kl;
        const int c8_0 = (d16 * 2 + 0) ^ (kl & 7);
        const int c8_1 = (d16 * 2 + 1) ^ (kl & 7);
        uint4* dst0 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_0 * 8);
        uint4* dst1 = reinterpret_cast<uint4*>(s_dst + kl * D + c8_1 * 8);
        if (gk < N_kv) {
            const int row = ring_mask ? (gk & ring_mask) : gk;
            const uint4 v = *reinterpret_cast<const uint4*>(
                codes + (size_t) row * kv_stride + (size_t) kv_h * D + d16 * 16);
            const __half sc = __ushort_as_half(
                scales[(size_t) row * sc_stride + (size_t) kv_h * SB + (d16 >> 1)]);
            const __half2 sc2 = __half2half2(sc);
            __half2 ha, hb, hc, hd;
            unpack_i8x4_scaled_f16x2(v.x, sc2, ha, hb);
            unpack_i8x4_scaled_f16x2(v.y, sc2, hc, hd);
            *dst0 = make_uint4(
                *reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb),
                *reinterpret_cast<const uint32_t*>(&hc), *reinterpret_cast<const uint32_t*>(&hd));
            unpack_i8x4_scaled_f16x2(v.z, sc2, ha, hb);
            unpack_i8x4_scaled_f16x2(v.w, sc2, hc, hd);
            *dst1 = make_uint4(
                *reinterpret_cast<const uint32_t*>(&ha), *reinterpret_cast<const uint32_t*>(&hb),
                *reinterpret_cast<const uint32_t*>(&hc), *reinterpret_cast<const uint32_t*>(&hd));
        } else {
            *dst0 = make_uint4(0, 0, 0, 0);
            *dst1 = make_uint4(0, 0, 0, 0);
        }
    }
}
// Kernel A: Dense Q8_0 Q-in-Registers FlashAttention (Br=128, 8 warps = 256 threads)
//   - D=256, Bc=32: 16 KiB SMEM, 0 STACK, 0 LOCAL, 0 LDL, 0 STL, 0 I2F
//   - D=128, Bc=64: 16 KiB SMEM, 0 STACK, 0 LOCAL, 0 LDL, 0 STL, 0 I2F
//   - D=64,  Bc=64:  8 KiB SMEM, 0 STACK, 0 LOCAL, 0 LDL, 0 STL, 0 I2F
// ============================================================================
template <int D, int GQA, int Bc>
__global__ void __launch_bounds__(256, 1)
fattn_q8_fp16tc_dense_sm75_kernel(FattnDenseParams p) {
    static_assert(D == 64 || D == 128 || D == 256);
    static_assert(Bc == 32 || Bc == 64);
    constexpr int Br          = 128;
    constexpr int NT          = 256;
    constexpr int C16         = D / 16;    // 4, 8, or 16
    constexpr int DT          = D / 8;     // 8, 16, or 32
    constexpr int DT4         = DT / 4;    // 2, 4, or 8
    constexpr int NC          = Bc / 8;    // 4 or 8
    constexpr int NC2         = NC / 2;    // 2 or 4
    constexpr int TOK_PER_CTA = Br / GQA;  // 16..128

    extern __shared__ uint8_t smem_raw[];
    __half* s_KV = reinterpret_cast<__half*>(smem_raw);  // [Bc * D] half (<= 16 KiB)

    const int tid  = threadIdx.x;

    // LPT reverse wave scheduling: longest causal rows first -> eliminates tail wave
    const int bx     = (gridDim.x - 1) - blockIdx.x;
    const int kv_h   = blockIdx.y;
    const int q_tok0 = bx * TOK_PER_CTA;
    if (q_tok0 >= p.N_q) return;

    const int max_q_tok = min(p.N_q - 1, q_tok0 + TOK_PER_CTA - 1);
    const int max_k     = p.whole ? (p.N_kv - 1) : min(p.N_kv - 1, p.q_start_pos + max_q_tok);

    if (max_k < 0) {
        const int w_r0     = (tid >> 5) * 16;
        const int g        = (tid & 31) >> 2;
        const int t        = tid & 3;
        const int r_hi     = w_r0 + g;
        const int r_lo     = r_hi + 8;
        const int q_tok_hi = q_tok0 + (r_hi / GQA);
        const int q_tok_lo = q_tok0 + (r_lo / GQA);
        if (q_tok_hi < p.N_q) {
            const int hd_hi = kv_h * GQA + (r_hi % GQA);
            float* dst_hi = p.O + ((size_t) q_tok_hi * p.n_head + hd_hi) * D;
#pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                dst_hi[dt * 8 + 2 * t + 0] = 0.0f;
                dst_hi[dt * 8 + 2 * t + 1] = 0.0f;
            }
            if (p.ml_out && t == 0) {
                const size_t hidx = (size_t) q_tok_hi * p.n_head + hd_hi;
                p.ml_out[hidx * 2 + 0] = -INFINITY;
                p.ml_out[hidx * 2 + 1] = 0.0f;
            }
        }
        if (q_tok_lo < p.N_q) {
            const int hd_lo = kv_h * GQA + (r_lo % GQA);
            float* dst_lo = p.O + ((size_t) q_tok_lo * p.n_head + hd_lo) * D;
#pragma unroll
            for (int dt = 0; dt < DT; ++dt) {
                dst_lo[dt * 8 + 2 * t + 0] = 0.0f;
                dst_lo[dt * 8 + 2 * t + 1] = 0.0f;
            }
            if (p.ml_out && t == 0) {
                const size_t hidx = (size_t) q_tok_lo * p.n_head + hd_lo;
                p.ml_out[hidx * 2 + 0] = -INFINITY;
                p.ml_out[hidx * 2 + 1] = 0.0f;
            }
        }
        return;
    }

    // 1. Load Q[128, D] ONCE into per-warp registers q_reg[C16][4] via s_KV staging + ldmatrix.x4
    uint32_t q_reg[C16][4];
    constexpr int Q_PASSES       = Br / Bc;  // 4 (Bc=32) or 2 (Bc=64)
    constexpr int WARPS_PER_PASS = Bc / 16;  // 2 or 4
    for (int pass = 0; pass < Q_PASSES; ++pass) {
        const int r_base = pass * Bc;
        constexpr int CHUNKS = (Bc * D) / 4;
        for (int idx = tid; idx < CHUNKS; idx += NT) {
            const int rl  = (idx * 4) / D;
            const int d0  = (idx * 4) % D;
            const int r   = r_base + rl;
            const int tok = q_tok0 + (r / GQA);
            const int hd  = kv_h * GQA + (r % GQA);
            float4 qv = make_float4(0.f, 0.f, 0.f, 0.f);
            if (tok < p.N_q) {
                qv = *reinterpret_cast<const float4*>(p.Q + ((size_t) tok * p.n_head + hd) * D + d0);
            }
            const int c8_swz = (d0 >> 3) ^ (rl & 7);
            __half2* dst = reinterpret_cast<__half2*>(s_KV + rl * D + c8_swz * 8 + (d0 & 4));
            dst[0] = __float22half2_rn(make_float2(qv.x, qv.y));
            dst[1] = __float22half2_rn(make_float2(qv.z, qv.w));
        }
        __syncthreads();
        const int warp = tid >> 5;
        if (warp >= pass * WARPS_PER_PASS && warp < (pass + 1) * WARPS_PER_PASS) {
            const int rl0    = (warp - pass * WARPS_PER_PASS) * 16;
            const int ld_r   = tid & 15;
            const int ld_sub = (tid & 31) >> 4;
#pragma unroll
            for (int c16 = 0; c16 < C16; ++c16) {
                const int qc8 = (c16 * 2 + ld_sub) ^ (ld_r & 7);
                ldmatrix_x4_b16(q_reg[c16][0], q_reg[c16][1], q_reg[c16][2], q_reg[c16][3],
                                s_KV + (rl0 + ld_r) * D + qc8 * 8);
            }
        }
        __syncthreads();
    }

    float m_hi = -INFINITY, m_lo = -INFINITY;
    float l_hi = 0.0f,      l_lo = 0.0f;
    float o_acc[DT][4];
#pragma unroll
    for (int dt = 0; dt < DT; ++dt) {
        o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f;
        o_acc[dt][2] = 0.0f; o_acc[dt][3] = 0.0f;
    }

    const int min_q_end = p.whole ? p.N_kv : min(p.N_kv, p.q_start_pos + q_tok0 + 1);

    for (int k0 = 0; k0 <= max_k; k0 += Bc) {
        // ---- Phase 1: Cooperative Zero-I2F Q8_0 -> FP16 Unpack of K[Bc, D] into s_KV ----
        load_q8_dense_tile_to_f16_smem<D, Bc, NT>(
            p.Kc, p.Ks, p.kv_stride, p.sc_stride, kv_h, p.ring_mask, k0, p.N_kv, s_KV, tid);
        __syncthreads();

        // ---- Phase 2: Pure Back-to-Back LDSM.M88.4(K) + HMMA.1688.F32.F16 ----
        float s_acc[NC][4];
#pragma unroll
        for (int nt = 0; nt < NC; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
        {
            const int ld_r   = tid & 15;
            const int ld_sub = (tid & 31) >> 4;
#pragma unroll
            for (int c16 = 0; c16 < C16; ++c16) {
                const uint32_t qa0 = q_reg[c16][0], qa1 = q_reg[c16][1];
                const uint32_t qb0 = q_reg[c16][2], qb1 = q_reg[c16][3];
#pragma unroll
                for (int nt2 = 0; nt2 < NC2; ++nt2) {
                    uint32_t k00, k10, k01, k11;
                    const int kr  = nt2 * 16 + ld_r;
                    const int kc8 = (c16 * 2 + ld_sub) ^ (kr & 7);
                    ldmatrix_x4_b16(k00, k10, k01, k11, s_KV + kr * D + kc8 * 8);

                    mma_m16n8k8_f32_f16(s_acc[nt2 * 2 + 0][0], s_acc[nt2 * 2 + 0][1],
                                        s_acc[nt2 * 2 + 0][2], s_acc[nt2 * 2 + 0][3], qa0, qa1, k00);
                    mma_m16n8k8_f32_f16(s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1],
                                        s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3], qa0, qa1, k10);
                    mma_m16n8k8_f32_f16(s_acc[nt2 * 2 + 0][0], s_acc[nt2 * 2 + 0][1],
                                        s_acc[nt2 * 2 + 0][2], s_acc[nt2 * 2 + 0][3], qb0, qb1, k01);
                    mma_m16n8k8_f32_f16(s_acc[nt2 * 2 + 1][0], s_acc[nt2 * 2 + 1][1],
                                        s_acc[nt2 * 2 + 1][2], s_acc[nt2 * 2 + 1][3], qb0, qb1, k11);
                }
            }
        }

        // ---- Phase 3: Online FP32 Softmax -> Pack P in Registers ----
        const bool need_mask = (k0 + Bc > min_q_end);
        const int t          = tid & 3;
        int q_end_hi = p.N_kv, q_end_lo = p.N_kv;
        if (need_mask && !p.whole) {
            const int r_hi = (tid >> 5) * 16 + ((tid & 31) >> 2);
            q_end_hi = min(p.N_kv, p.q_start_pos + q_tok0 + (r_hi / GQA) + 1);
            q_end_lo = min(p.N_kv, p.q_start_pos + q_tok0 + ((r_hi + 8) / GQA) + 1);
        }
        float m_hi_loc = -INFINITY, m_lo_loc = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < NC; ++nt) {
            if (need_mask) {
                const int gk0 = k0 + nt * 8 + 2 * t + 0;
                const int gk1 = gk0 + 1;
                s_acc[nt][0] = (gk0 < q_end_hi) ? (s_acc[nt][0] * p.scale_log2e) : -INFINITY;
                s_acc[nt][1] = (gk1 < q_end_hi) ? (s_acc[nt][1] * p.scale_log2e) : -INFINITY;
                s_acc[nt][2] = (gk0 < q_end_lo) ? (s_acc[nt][2] * p.scale_log2e) : -INFINITY;
                s_acc[nt][3] = (gk1 < q_end_lo) ? (s_acc[nt][3] * p.scale_log2e) : -INFINITY;
            } else {
                s_acc[nt][0] *= p.scale_log2e;
                s_acc[nt][1] *= p.scale_log2e;
                s_acc[nt][2] *= p.scale_log2e;
                s_acc[nt][3] *= p.scale_log2e;
            }
            m_hi_loc = fmaxf(m_hi_loc, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            m_lo_loc = fmaxf(m_lo_loc, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        m_hi_loc = fmaxf(m_hi_loc, __shfl_xor_sync(0xffffffffu, m_hi_loc, 1));
        m_hi_loc = fmaxf(m_hi_loc, __shfl_xor_sync(0xffffffffu, m_hi_loc, 2));
        m_lo_loc = fmaxf(m_lo_loc, __shfl_xor_sync(0xffffffffu, m_lo_loc, 1));
        m_lo_loc = fmaxf(m_lo_loc, __shfl_xor_sync(0xffffffffu, m_lo_loc, 2));

        const float m_hi_new = fmaxf(m_hi, m_hi_loc);
        const float m_lo_new = fmaxf(m_lo, m_lo_loc);
        const float a_hi = (m_hi > -1e30f && m_hi_new > -1e30f) ? exp2f(m_hi - m_hi_new) : 0.0f;
        const float a_lo = (m_lo > -1e30f && m_lo_new > -1e30f) ? exp2f(m_lo - m_lo_new) : 0.0f;

        float l_hi_loc = 0.0f, l_lo_loc = 0.0f;
        uint32_t p_reg[NC][2];
#pragma unroll
        for (int nt = 0; nt < NC; ++nt) {
            const float p0 = (m_hi_new > -1e30f) ? exp2f(s_acc[nt][0] - m_hi_new) : 0.0f;
            const float p1 = (m_hi_new > -1e30f) ? exp2f(s_acc[nt][1] - m_hi_new) : 0.0f;
            const float p2 = (m_lo_new > -1e30f) ? exp2f(s_acc[nt][2] - m_lo_new) : 0.0f;
            const float p3 = (m_lo_new > -1e30f) ? exp2f(s_acc[nt][3] - m_lo_new) : 0.0f;
            l_hi_loc += p0 + p1;
            l_lo_loc += p2 + p3;
            p_reg[nt][0] = pack_f2_to_h2(p0, p1);
            p_reg[nt][1] = pack_f2_to_h2(p2, p3);
        }
        l_hi_loc += __shfl_xor_sync(0xffffffffu, l_hi_loc, 1);
        l_hi_loc += __shfl_xor_sync(0xffffffffu, l_hi_loc, 2);
        l_lo_loc += __shfl_xor_sync(0xffffffffu, l_lo_loc, 1);
        l_lo_loc += __shfl_xor_sync(0xffffffffu, l_lo_loc, 2);

        l_hi = l_hi * a_hi + l_hi_loc;
        l_lo = l_lo * a_lo + l_lo_loc;
        m_hi = m_hi_new;
        m_lo = m_lo_new;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            o_acc[dt][0] *= a_hi; o_acc[dt][1] *= a_hi;
            o_acc[dt][2] *= a_lo; o_acc[dt][3] *= a_lo;
        }

        // ---- Phase 4: Reuse s_KV Union for Zero-I2F Q8_0 -> FP16 Unpack of V[Bc, D] ----
        __syncthreads();
        load_q8_dense_tile_to_f16_smem<D, Bc, NT>(
            p.Vc, p.Vs, p.kv_stride, p.sc_stride, kv_h, p.ring_mask, k0, p.N_kv, s_KV, tid);
        __syncthreads();

        // ---- Phase 5: Hardware Transpose LDSM.MT88.4(V^T) + HMMA.1688.F32.F16 ----
        {
            const int vt_r = tid & 7;
            const int vt_m = (tid & 31) >> 3;
#pragma unroll
            for (int ks = 0; ks < NC; ++ks) {
                const uint32_t pa0 = p_reg[ks][0];
                const uint32_t pa1 = p_reg[ks][1];
                const int vr = ks * 8 + vt_r;
#pragma unroll
                for (int d4 = 0; d4 < DT4; ++d4) {
                    uint32_t v0, v1, v2, v3;
                    const int vc8 = (d4 * 4 + vt_m) ^ (vr & 7);
                    ldmatrix_x4_trans_b16(v0, v1, v2, v3, s_KV + vr * D + vc8 * 8);

                    mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 0][0], o_acc[d4 * 4 + 0][1],
                                        o_acc[d4 * 4 + 0][2], o_acc[d4 * 4 + 0][3], pa0, pa1, v0);
                    mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 1][0], o_acc[d4 * 4 + 1][1],
                                        o_acc[d4 * 4 + 1][2], o_acc[d4 * 4 + 1][3], pa0, pa1, v1);
                    mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 2][0], o_acc[d4 * 4 + 2][1],
                                        o_acc[d4 * 4 + 2][2], o_acc[d4 * 4 + 2][3], pa0, pa1, v2);
                    mma_m16n8k8_f32_f16(o_acc[d4 * 4 + 3][0], o_acc[d4 * 4 + 3][1],
                                        o_acc[d4 * 4 + 3][2], o_acc[d4 * 4 + 3][3], pa0, pa1, v3);
                }
            }
        }
        __syncthreads();
    }

    // ---- Phase 6: Epilogue Normalization & Optional Natural-Log ml_out ----
    const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const int ep_r_hi     = (tid >> 5) * 16 + ((tid & 31) >> 2);
    const int ep_r_lo     = ep_r_hi + 8;
    const int t           = tid & 3;
    const int ep_q_tok0   = ((int) gridDim.x - 1 - (int) blockIdx.x) * TOK_PER_CTA;
    const int ep_q_tok_hi = ep_q_tok0 + (ep_r_hi / GQA);
    const int ep_q_tok_lo = ep_q_tok0 + (ep_r_lo / GQA);
    if (ep_q_tok_hi < p.N_q) {
        const int hd_hi = kv_h * GQA + (ep_r_hi % GQA);
        float* dst_hi = p.O + ((size_t) ep_q_tok_hi * p.n_head + hd_hi) * D;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            dst_hi[dt * 8 + 2 * t + 0] = o_acc[dt][0] * inv_hi;
            dst_hi[dt * 8 + 2 * t + 1] = o_acc[dt][1] * inv_hi;
        }
        if (p.ml_out && t == 0) {
            const size_t hidx = (size_t) ep_q_tok_hi * p.n_head + hd_hi;
            p.ml_out[hidx * 2 + 0] = (m_hi > -1e30f) ? (m_hi * kLn2) : -INFINITY;
            p.ml_out[hidx * 2 + 1] = l_hi;
        }
    }
    if (ep_q_tok_lo < p.N_q) {
        const int hd_lo = kv_h * GQA + (ep_r_lo % GQA);
        float* dst_lo = p.O + ((size_t) ep_q_tok_lo * p.n_head + hd_lo) * D;
#pragma unroll
        for (int dt = 0; dt < DT; ++dt) {
            dst_lo[dt * 8 + 2 * t + 0] = o_acc[dt][2] * inv_lo;
            dst_lo[dt * 8 + 2 * t + 1] = o_acc[dt][3] * inv_lo;
        }
        if (p.ml_out && t == 0) {
            const size_t hidx = (size_t) ep_q_tok_lo * p.n_head + hd_lo;
            p.ml_out[hidx * 2 + 0] = (m_lo > -1e30f) ? (m_lo * kLn2) : -INFINITY;
            p.ml_out[hidx * 2 + 1] = l_lo;
        }
    }
}

void configure_fattn_attrs_once() {
    static std::once_flag flag;
    std::call_once(flag, []() {
        auto cfg = [](auto fn, int smem_b) {
            if (smem_b > 0) cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_b);
            cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        };
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<128, 1, 64>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<128, 2, 64>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<128, 4, 64>, 16384);
        cfg(fattn_q8_fp16tc_dense_sm75_kernel<128, 8, 64>, 16384);
        cudaGetLastError();
    });
}

template <int GQA>
void launch_dense_gqa_128(const FattnDenseParams& p, cudaStream_t s) {
    constexpr int Br = 128;
    constexpr int Bc = 64;
    constexpr int TOK_PER_CTA = Br / GQA;
    const dim3 grid((p.N_q + TOK_PER_CTA - 1) / TOK_PER_CTA, p.kv_heads);
    const size_t smem = (size_t) Bc * 128 * sizeof(__half);
    fattn_q8_fp16tc_dense_sm75_kernel<128, GQA, Bc><<<grid, 256, smem, s>>>(p);
}

bool dispatch_dense_gqa_128(int G, const FattnDenseParams& p, cudaStream_t s) {
    switch (G) {
        case 1: launch_dense_gqa_128<1>(p, s); break;
        case 2: launch_dense_gqa_128<2>(p, s); break;
        case 4: launch_dense_gqa_128<4>(p, s); break;
        case 8: launch_dense_gqa_128<8>(p, s); break;
        default: return false;
    }
    return cudaGetLastError() == cudaSuccess;
}

bool fattn_q8_sm75_enabled() {
    const char* v = std::getenv("STRATA_FATTN_Q8_SM75");
    return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
}

}  // namespace

bool fattn_q8_sm75_available() {
    if (!fattn_q8_sm75_enabled()) return false;
    static int cached[16] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (cached[dev] < 0) {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            maj == 7 && min == 5) {
            cached[dev] = 1;
            configure_fattn_attrs_once();
        } else {
            cached[dev] = 0;
        }
    }
    return cached[dev] == 1;
}

bool fattn_q8_dense_sm75(const float* q, KvQ8 kq8, KvQ8 vq8, std::int64_t pos, int n, float* out, int dim,
                         int n_head, int kv_heads, float scale, void* stream, bool whole, float* ml_out, int ring) {
    if (dim == 256) {
        // 照配方重写路径（不使用 shale 代码）
        return fattn_q8_dense_d256_rewritten(q, kq8, vq8, pos, n, out, dim, n_head, kv_heads, scale, stream, whole,
                                             ml_out, ring);
    }
    if (dim != 128) return false;  // d64: Unsupported in v0
    if (!fattn_q8_sm75_available()) return false;
    if (!q || !kq8.codes || !kq8.scales || !vq8.codes || !vq8.scales || !out) return false;
    if (n < 16 || pos + n <= 0 || kv_heads <= 0 || n_head <= 0 || (n_head % kv_heads) != 0) return false;
    if (kq8.rs != vq8.rs || kq8.ss != vq8.ss) return false;
    if (ring > 0 && (ring & (ring - 1)) != 0) return false;
    const int ring_mask = (ring > 0) ? (ring - 1) : 0;
    const int G = n_head / kv_heads;
    if (G != 1 && G != 2 && G != 4 && G != 8) return false;

    const size_t kv_stride = kq8.rs ? kq8.rs : (size_t) kv_heads * dim;
    const size_t sc_stride = kq8.ss ? kq8.ss : (kv_stride >> 5);
    const FattnDenseParams p{
        q, kq8.codes, kq8.scales, vq8.codes, vq8.scales, out, ml_out,
        kv_stride, sc_stride, (int) pos, n, (int) (pos + n),
        n_head, kv_heads, scale * kLog2E, ring_mask, whole
    };
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    return dispatch_dense_gqa_128(G, p, s);
}

bool fattn_q8_qsa_sm75(const float*, KvQ8, KvQ8, const std::int32_t*, int, const std::int32_t*, float*, int, int, int,
                       int, float, int, void*, std::int64_t, const long long*, int, float*, std::size_t) {
    // QSA 稀疏路径 v0 未移植。
    return false;
}

}  // namespace pt10::kernels
