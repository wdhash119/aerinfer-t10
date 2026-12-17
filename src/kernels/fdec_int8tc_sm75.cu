// SPDX-License-Identifier: MIT
// provenance: shale (VecSzn / PolyStrata) engine/src/poly/fdec_int8tc_sm75.cu @ a8dc9f388181be32e863747226e333b640d8c99a
// 移植说明（w-kernel）：namespace strata::poly -> pt10::kernels；Kvq8 -> KvQ8；模块头换成 pt10 私有头；
// 语义修正 1 处（见 1tile kernel Phase 3：full-mask __shfl_xor_sync -> __activemask()，修复上游分歧死锁）；
// 其余内核与主机调度逻辑保持上游语义（仅做符号适配）。上游 q8_1_finite 辅助已一并移植到 src/kernels/q8_1_finite.hpp。
// src/poly/fdec_int8tc_sm75.cu - Shale v0.3 Architecture 4:
//   sm_75 Native mma.sync.aligned.m8n8k16.row.col.s32.{s8,u8}.s8.s32 + ldmatrix Q8_0 Flash-Decode
//   - 2-slice 14-bit Q (Q_hi + Q_lo/128) via IMMA.8816.S8.S8
//   - Online FP32 exp2f Softmax with exact per-token causal truncation
//   - Unsigned P_u8 in [0, 255] via native IMMA.8816.U8.S8 with exact 16-key V Q8_0 scale folding
//   - Warp-Split-D2 for D=256 multi-token kernel -> o_acc <= 32 regs/thread, 0 B STACK, 0 B LOCAL, 0 LDL, 0 STL!
#define STRATA_Q81_FASTMATH_DIV 1
#include "kernels.hpp"
#include "q8_1_finite.hpp"

#if !defined(GGML_USE_HIP) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL)



#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <mutex>

namespace pt10::kernels {

bool fdec_int8tc_enabled() {
    static const bool on = [] {
        const char* v = std::getenv("STRATA_FDEC_INT8TC");
        return v == nullptr || v[0] == '\0' || std::atoi(v) != 0;
    }();
    return on;
}

namespace {

int fdec_d6b_v05_mask() {
    static const int mask = [] {
        const char* v = std::getenv("STRATA_D6B_V05");
        if (v && v[0] != '\0') return std::atoi(v);
        return 7;
    }();
    return mask;
}

struct FdecQ81Block {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(FdecQ81Block) == 36, "q8_1 block");

constexpr float kLog2E = 1.4426950408889634f;
constexpr float kLn2   = 0.6931471805599453f;
constexpr int   kMaxSplitBudgetFloats = (8 << 20) / sizeof(float);  // <= 8 MiB Split-KV workspace cap

__device__ __forceinline__ void mma_m8n8k16_s8s8(int& d0, int& d1, uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(d0), "+r"(d1)
        : "r"(a), "r"(b));
#else
    (void) d0; (void) d1; (void) a; (void) b;
#endif
}

__device__ __forceinline__ void mma_m8n8k16_u8s8(int& d0, int& d1, uint32_t a, uint32_t b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    asm volatile(
        "mma.sync.aligned.m8n8k16.row.col.s32.u8.s8.s32 "
        "{%0, %1}, {%2}, {%3}, {%0, %1};"
        : "+r"(d0), "+r"(d1)
        : "r"(a), "r"(b));
#else
    (void) d0; (void) d1; (void) a; (void) b;
#endif
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t& r0, uint32_t& r1, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0, %1}, [%2];"
                 : "=r"(r0), "=r"(r1) : "r"(addr));
#else
    r0 = r1 = 0; (void) smem_ptr;
#endif
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr));
#else
    r0 = r1 = r2 = r3 = 0; (void) smem_ptr;
#endif
}

__device__ __forceinline__ uint32_t pack4_u8(int a, int b, int c, int d) {
    return (uint32_t)(a & 0xFF) | ((uint32_t)(b & 0xFF) << 8) |
           ((uint32_t)(c & 0xFF) << 16) | ((uint32_t)(d & 0xFF) << 24);
}

__device__ __forceinline__ void transpose_4x4_bytes(
    uint32_t k0, uint32_t k1, uint32_t k2, uint32_t k3,
    uint32_t& d0, uint32_t& d1, uint32_t& d2, uint32_t& d3) {
    const uint32_t t0 = __byte_perm(k0, k1, 0x5140);
    const uint32_t t1 = __byte_perm(k2, k3, 0x5140);
    const uint32_t t2 = __byte_perm(k0, k1, 0x7362);
    const uint32_t t3 = __byte_perm(k2, k3, 0x7362);
    d0 = __byte_perm(t0, t1, 0x5410);
    d1 = __byte_perm(t0, t1, 0x7632);
    d2 = __byte_perm(t2, t3, 0x5410);
    d3 = __byte_perm(t2, t3, 0x7632);
}

__device__ __forceinline__ float h16_to_f32(uint16_t bits) {
    return __half2float(__ushort_as_half(bits));
}

struct UvaQsaDecParams {
    const int8_t* hKc;
    const uint16_t* hKs;
    const int8_t* hVc;
    const uint16_t* hVs;
    const int8_t* cKc;
    const uint16_t* cKs;
    const int8_t* cVc;
    const uint16_t* cVs;
    size_t h_kv_stride;
    size_t h_sc_stride;
    int ring_mask;
    int hot_margin;
};

// Vectorized uint4 (LDG.E.128) cooperative load + 4x4 byte transpose of V into s_KV as [BK/16][DT][8 dims][16 keys]
template <int D, int BK, int NT, bool SPARSE, bool HYBRID_UVA = false>
__device__ __forceinline__ void load_v_transposed_u4(
    const int8_t* __restrict__ Vc, const uint16_t* __restrict__ Vs,
    size_t kv_stride, size_t sc_stride, int kv_h, int ring,
    const int* __restrict__ s_cell, int k0, int r_end,
    int8_t* __restrict__ s_KV, float (*s_KVd)[D / 32], int tid,
    UvaQsaDecParams uva = {}, int hot_lo = 0) {
    constexpr int SB = D / 32;
    constexpr int DT = D / 8;
    constexpr int N_U4 = D / 16;
    constexpr int TOTAL_BLOCKS = (BK / 4) * N_U4;
    for (int bidx = tid; bidx < TOTAL_BLOCKS; bidx += NT) {
        const int kq  = bidx / N_U4;
        const int d16 = bidx % N_U4;
        const int kg  = kq >> 2;
        const int k4  = (kq & 3) * 4;
        const int lk0 = kq * 4;
        uint4 v[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            int row_idx;
            if constexpr (SPARSE) {
                row_idx = s_cell[lk0 + j];
            } else {
                const int gk = k0 + lk0 + j;
                row_idx = (gk < r_end) ? (ring > 0 ? (gk % ring) : gk) : -1;
            }
            if (row_idx >= 0) {
                if constexpr (HYBRID_UVA) {
                    if (row_idx & 0x40000000) {
                        const int cr = row_idx & 0x3fffffff;
                        v[j] = *reinterpret_cast<const uint4*>(uva.cVc + (size_t) cr * uva.h_kv_stride + (size_t) kv_h * D + d16 * 16);
                    } else if (row_idx >= hot_lo) {
                        const int rr = row_idx & uva.ring_mask;
                        v[j] = *reinterpret_cast<const uint4*>(Vc + (size_t) rr * kv_stride + (size_t) kv_h * D + d16 * 16);
                    } else {
                        v[j] = *reinterpret_cast<const uint4*>(uva.hVc + (size_t) row_idx * uva.h_kv_stride + (size_t) kv_h * D + d16 * 16);
                    }
                } else {
                    v[j] = *reinterpret_cast<const uint4*>(Vc + (size_t) row_idx * kv_stride + (size_t) kv_h * D + d16 * 16);
                }
            } else {
                v[j] = make_uint4(0, 0, 0, 0);
            }
        }
        const int dt0 = d16 * 2;
        int8_t* dst0 = s_KV + ((kg * DT + dt0) * 8) * 16 + k4;
        uint32_t d0, d1, d2, d3;
        transpose_4x4_bytes(v[0].x, v[1].x, v[2].x, v[3].x, d0, d1, d2, d3);
        *reinterpret_cast<uint32_t*>(dst0 + 0 * 16) = d0;
        *reinterpret_cast<uint32_t*>(dst0 + 1 * 16) = d1;
        *reinterpret_cast<uint32_t*>(dst0 + 2 * 16) = d2;
        *reinterpret_cast<uint32_t*>(dst0 + 3 * 16) = d3;

        transpose_4x4_bytes(v[0].y, v[1].y, v[2].y, v[3].y, d0, d1, d2, d3);
        *reinterpret_cast<uint32_t*>(dst0 + 4 * 16) = d0;
        *reinterpret_cast<uint32_t*>(dst0 + 5 * 16) = d1;
        *reinterpret_cast<uint32_t*>(dst0 + 6 * 16) = d2;
        *reinterpret_cast<uint32_t*>(dst0 + 7 * 16) = d3;

        int8_t* dst1 = dst0 + 128;
        transpose_4x4_bytes(v[0].z, v[1].z, v[2].z, v[3].z, d0, d1, d2, d3);
        *reinterpret_cast<uint32_t*>(dst1 + 0 * 16) = d0;
        *reinterpret_cast<uint32_t*>(dst1 + 1 * 16) = d1;
        *reinterpret_cast<uint32_t*>(dst1 + 2 * 16) = d2;
        *reinterpret_cast<uint32_t*>(dst1 + 3 * 16) = d3;

        transpose_4x4_bytes(v[0].w, v[1].w, v[2].w, v[3].w, d0, d1, d2, d3);
        *reinterpret_cast<uint32_t*>(dst1 + 4 * 16) = d0;
        *reinterpret_cast<uint32_t*>(dst1 + 5 * 16) = d1;
        *reinterpret_cast<uint32_t*>(dst1 + 6 * 16) = d2;
        *reinterpret_cast<uint32_t*>(dst1 + 7 * 16) = d3;
    }
    for (int i = tid; i < BK * SB; i += NT) {
        const int kl = i / SB;
        const int sb = i % SB;
        int row_idx;
        if constexpr (SPARSE) {
            row_idx = s_cell[kl];
        } else {
            const int gk = k0 + kl;
            row_idx = (gk < r_end) ? (ring > 0 ? (gk % ring) : gk) : -1;
        }
        float sc_val = 0.0f;
        if (row_idx >= 0) {
            if constexpr (HYBRID_UVA) {
                if (row_idx & 0x40000000) {
                    const int cr = row_idx & 0x3fffffff;
                    sc_val = h16_to_f32(uva.cVs[(size_t) cr * uva.h_sc_stride + (size_t) kv_h * SB + sb]);
                } else if (row_idx >= hot_lo) {
                    const int rr = row_idx & uva.ring_mask;
                    sc_val = h16_to_f32(Vs[(size_t) rr * sc_stride + (size_t) kv_h * SB + sb]);
                } else {
                    sc_val = h16_to_f32(uva.hVs[(size_t) row_idx * uva.h_sc_stride + (size_t) kv_h * SB + sb]);
                }
            } else {
                sc_val = h16_to_f32(Vs[(size_t) row_idx * sc_stride + (size_t) kv_h * SB + sb]);
            }
        }
        s_KVd[kl][sb] = sc_val;
    }
}

// ============================================================================
// Kernel A: 1-Tile (nq <= 8) Dense OR Per-Token QSA Sparse Flash-Decode
//   - Grid: (n_splits, kv_heads, grid_z) where grid_z = 1 (dense) or rows (QSA sparse)
//   - Block: 128 threads (4 warps x 16 keys/warp = 64 keys/step)
//   - Supports D in {64, 128, 256}, any gqa_ratio in {1, 2, 4, 8}, exact per-row causal mask
//   - Register count: ~90 (D=64) / ~128 (D=128) / ~168 (D=256), 0 B STACK, 0 B LOCAL, 0 LDL, 0 STL!
// ============================================================================
template <int D, bool SPARSE, bool HYBRID_UVA = false>
__global__ void __launch_bounds__(128, (D == 256) ? 3 : 4)
fdec_int8tc_1tile_kernel(
    const float* __restrict__ Q,
    const int8_t* __restrict__ Kc, const uint16_t* __restrict__ Ks,
    const int8_t* __restrict__ Vc, const uint16_t* __restrict__ Vs,
    size_t kv_stride, size_t sc_stride,
    long long pos, const long long* __restrict__ at,
    const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
    float* __restrict__ O_part, float* __restrict__ ML_part,
    int M, int n_head, int kv_heads, int G, int n_splits, float scale_log2e, bool whole, int ring,
    UvaQsaDecParams uva = {}) {
    static_assert(D == 64 || D == 128 || D == 256);
    constexpr int SB   = D / 32;
    constexpr int DT   = D / 8;
    constexpr int BK_W = 16;
    constexpr int BK   = 4 * BK_W;  // 64

    __shared__ alignas(16) int8_t s_Qhi[8][D];
    __shared__ alignas(16) int8_t s_Qlo[8][D];
    __shared__ alignas(16) float  s_Qd[8][SB];
    __shared__ alignas(16) int8_t s_KV[BK * D];
    __shared__ alignas(16) float  s_KVd[BK][SB];
    __shared__ int   s_cell[SPARSE ? BK : 1];
    __shared__ int   s_qend[8];
    __shared__ float s_wm[4][8];
    __shared__ float s_wl[4][8];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int split = blockIdx.x;
    const int kv_h  = blockIdx.y;
    const int qi_sp = blockIdx.z;  // sparse token index (0 for dense)

    int total_keys = 0;
    int base_pos_i = 0;
    int nq = 0;
    if constexpr (SPARSE) {
        total_keys = sel_count[qi_sp];
        nq = G;
    } else {
        const long long bp = at ? *at : pos;
        base_pos_i = (int) bp;
        total_keys = base_pos_i + M;
        nq = M * G;
    }

    const int keys_per_split = ((total_keys + n_splits - 1) / n_splits + 15) & ~15;
    const int r_begin = split * keys_per_split;
    const int r_end   = min(total_keys, r_begin + keys_per_split);

    if (r_begin >= r_end) {
        if (tid < nq) {
            const int tok = SPARSE ? qi_sp : (tid / G);
            const int hd  = SPARSE ? tid   : (tid % G);
            const size_t h_idx = ((size_t) split * M + tok) * n_head + (size_t) kv_h * G + hd;
            ML_part[h_idx * 2 + 0] = -INFINITY;
            ML_part[h_idx * 2 + 1] = 0.0f;
        }
        return;
    }

    // 1. 2-slice 14-bit quantization of Q[8, D] + causal limits
    if (tid < 8) {
        if constexpr (SPARSE) {
            s_qend[tid] = (tid < nq) ? r_end : 0;
        } else {
            const int tok = tid / G;
            s_qend[tid] = (tid < nq) ? (whole ? total_keys : (base_pos_i + tok + 1)) : 0;
        }
    }
    for (int idx = warp; idx < 8 * SB; idx += 4) {
        const int qr = idx / SB;
        const int sb = idx % SB;
        float v = 0.0f;
        if (qr < nq) {
            const int tok = SPARSE ? qi_sp : (qr / G);
            const int hd  = SPARSE ? qr    : (qr % G);
            v = Q[((size_t) tok * n_head + (size_t) kv_h * G + hd) * D + sb * 32 + lane];
        }
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dq  = (amax > 0.f) ? (amax / 127.0f) : 0.0f;
        const float inv = (amax > 0.f) ? (127.0f / amax) : 0.0f;
        const float scaled = v * inv;
        const int qhi = (amax > 0.f) ? __float2int_rn(scaled) : 0;
        const float rem = (scaled - (float) qhi) * 128.0f;
        const int qlo = (amax > 0.f) ? max(-127, min(127, __float2int_rn(rem))) : 0;
        s_Qhi[qr][sb * 32 + lane] = (int8_t) qhi;
        s_Qlo[qr][sb * 32 + lane] = (int8_t) qlo;
        if (lane == 0) s_Qd[qr][sb] = dq;
    }
    __syncthreads();

    float m_acc = -INFINITY;
    float l_acc = 0.0f;
    float o_acc[DT][2];
#pragma unroll
    for (int dt = 0; dt < DT; ++dt) { o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; }

    const int q_end  = s_qend[g];
    const int src_lo = (lane & ~3) | ((t & 1) * 2);
    const int src_hi = src_lo + 1;
    int hot_lo = 0;
    if constexpr (HYBRID_UVA) {
        const long long cur_pos = at ? *at : pos;
        const long long lo = cur_pos + (long long) uva.hot_margin - (long long) (uva.ring_mask + 1);
        hot_lo = (lo > 0) ? (int) lo : 0;
    }

    for (int k0 = r_begin; k0 < r_end; k0 += BK) {
        if constexpr (SPARSE) {
            if (tid < BK) {
                const int c = k0 + tid;
                int cell = (c < r_end) ? sel_ids[(size_t) qi_sp * sel_cap + c] : -1;
                if constexpr (!HYBRID_UVA) {
                    if (cell >= 0 && ring > 0) cell %= ring;
                }
                s_cell[tid] = cell;
            }
            __syncthreads();
        }

        // ---- Phase 1: Load K[BK, D] (uint4 LDG.E.128) + Ks ----
        const int total_u4 = (BK * D) >> 4;
        for (int i = tid; i < total_u4; i += 128) {
            const int kl = (i << 4) / D;
            const int d0 = (i << 4) % D;
            int row_idx;
            if constexpr (SPARSE) {
                row_idx = s_cell[kl];
            } else {
                const int gk = k0 + kl;
                row_idx = (gk < r_end) ? (ring > 0 ? (gk % ring) : gk) : -1;
            }
            uint4 v;
            if (row_idx >= 0) {
                if constexpr (HYBRID_UVA) {
                    if (row_idx & 0x40000000) {
                        const int cr = row_idx & 0x3fffffff;
                        v = *reinterpret_cast<const uint4*>(uva.cKc + (size_t) cr * uva.h_kv_stride + (size_t) kv_h * D + d0);
                    } else if (row_idx >= hot_lo) {
                        const int rr = row_idx & uva.ring_mask;
                        v = *reinterpret_cast<const uint4*>(Kc + (size_t) rr * kv_stride + (size_t) kv_h * D + d0);
                    } else {
                        v = *reinterpret_cast<const uint4*>(uva.hKc + (size_t) row_idx * uva.h_kv_stride + (size_t) kv_h * D + d0);
                    }
                } else {
                    v = *reinterpret_cast<const uint4*>(Kc + (size_t) row_idx * kv_stride + (size_t) kv_h * D + d0);
                }
            } else {
                v = make_uint4(0, 0, 0, 0);
            }
            reinterpret_cast<uint4*>(s_KV)[i] = v;
        }
        for (int i = tid; i < BK * SB; i += 128) {
            const int kl = i / SB;
            const int sb = i % SB;
            int row_idx;
            if constexpr (SPARSE) {
                row_idx = s_cell[kl];
            } else {
                const int gk = k0 + kl;
                row_idx = (gk < r_end) ? (ring > 0 ? (gk % ring) : gk) : -1;
            }
            float sc_val = 0.0f;
            if (row_idx >= 0) {
                if constexpr (HYBRID_UVA) {
                    if (row_idx & 0x40000000) {
                        const int cr = row_idx & 0x3fffffff;
                        sc_val = h16_to_f32(uva.cKs[(size_t) cr * uva.h_sc_stride + (size_t) kv_h * SB + sb]);
                    } else if (row_idx >= hot_lo) {
                        const int rr = row_idx & uva.ring_mask;
                        sc_val = h16_to_f32(Ks[(size_t) rr * sc_stride + (size_t) kv_h * SB + sb]);
                    } else {
                        sc_val = h16_to_f32(uva.hKs[(size_t) row_idx * uva.h_sc_stride + (size_t) kv_h * SB + sb]);
                    }
                } else {
                    sc_val = h16_to_f32(Ks[(size_t) row_idx * sc_stride + (size_t) kv_h * SB + sb]);
                }
            }
            s_KVd[kl][sb] = sc_val;
        }
        __syncthreads();

        const int w_k0 = warp * BK_W;
        const bool active = (k0 + w_k0 < r_end);
        float p00 = 0.f, p01 = 0.f, p10 = 0.f, p11 = 0.f;

        if (active) {
            // ---- Phase 2: 2-Slice QK^T via ldmatrix + mma.m8n8k16.s8s8 ----
            float s00 = 0.f, s01 = 0.f, s10 = 0.f, s11 = 0.f;
            const int8_t* k_wbase = s_KV + w_k0 * D;
            const int kl_ld = ((lane >> 4) * 8) + (lane & 7);
            const int kh_ld = ((lane >> 3) & 1) * 16;
#pragma unroll 1
            for (int sb = 0; sb < SB; ++sb) {
                const float qd = s_Qd[g][sb];
                uint32_t qh0, qh1, ql0, ql1, kb0, kb1, kb2, kb3;
                const int q_off = sb * 32 + kh_ld;
                ldmatrix_x2(qh0, qh1, &s_Qhi[lane & 7][q_off]);
                ldmatrix_x2(ql0, ql1, &s_Qlo[lane & 7][q_off]);
                ldmatrix_x4(kb0, kb1, kb2, kb3, k_wbase + kl_ld * D + sb * 32 + kh_ld);

                int h00 = 0, h01 = 0, h10 = 0, h11 = 0;
                int l00 = 0, l01 = 0, l10 = 0, l11 = 0;
                mma_m8n8k16_s8s8(h00, h01, qh0, kb0); mma_m8n8k16_s8s8(h00, h01, qh1, kb1);
                mma_m8n8k16_s8s8(h10, h11, qh0, kb2); mma_m8n8k16_s8s8(h10, h11, qh1, kb3);
                mma_m8n8k16_s8s8(l00, l01, ql0, kb0); mma_m8n8k16_s8s8(l00, l01, ql1, kb1);
                mma_m8n8k16_s8s8(l10, l11, ql0, kb2); mma_m8n8k16_s8s8(l10, l11, ql1, kb3);

                constexpr float kLo = 1.0f / 128.0f;
                s00 = fmaf(fmaf((float) l00, kLo, (float) h00), qd * s_KVd[w_k0 + 2 * t + 0][sb], s00);
                s01 = fmaf(fmaf((float) l01, kLo, (float) h01), qd * s_KVd[w_k0 + 2 * t + 1][sb], s01);
                s10 = fmaf(fmaf((float) l10, kLo, (float) h10), qd * s_KVd[w_k0 + 8 + 2 * t + 0][sb], s10);
                s11 = fmaf(fmaf((float) l11, kLo, (float) h11), qd * s_KVd[w_k0 + 8 + 2 * t + 1][sb], s11);
            }

            // ---- Phase 3: Online FP32 Softmax with exact causal mask ----
            const int rk00 = k0 + w_k0 + 2 * t + 0;
            const int eff_end = min(r_end, q_end);
            s00 = (rk00 + 0 < eff_end) ? (s00 * scale_log2e) : -INFINITY;
            s01 = (rk00 + 1 < eff_end) ? (s01 * scale_log2e) : -INFINITY;
            s10 = (rk00 + 8 < eff_end) ? (s10 * scale_log2e) : -INFINITY;
            s11 = (rk00 + 9 < eff_end) ? (s11 * scale_log2e) : -INFINITY;

            float m_loc = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
            m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, 1));
            m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, 2));
            const float m_new = fmaxf(m_acc, m_loc);
            if (m_new > -1e30f) {
                const float alpha = (m_acc > -1e30f) ? exp2f(m_acc - m_new) : 0.0f;
                p00 = exp2f(s00 - m_new);
                p01 = exp2f(s01 - m_new);
                p10 = exp2f(s10 - m_new);
                p11 = exp2f(s11 - m_new);
                float l_loc = (p00 + p01) + (p10 + p11);
                // 移植修正（w-kernel）：m_new <= -1e30f 的 lane-group（如 M*G < 8 时的空行）不进入本分支，
                // 用 activemask 代替 full mask，避免上游 a8dc9f3 在此处的 warp 分歧死锁（4-lane 组内分支一致）。
                const unsigned active_mask = __activemask();
                l_loc += __shfl_xor_sync(active_mask, l_loc, 1);
                l_loc += __shfl_xor_sync(active_mask, l_loc, 2);
                l_acc = l_acc * alpha + l_loc;
                m_acc = m_new;
#pragma unroll
                for (int dt = 0; dt < DT; ++dt) {
                    o_acc[dt][0] *= alpha;
                    o_acc[dt][1] *= alpha;
                }
            }
        }

        // ---- Phase 4: Vectorized uint4 (LDG.E.128) Load & Transpose V ----
        __syncthreads();
        load_v_transposed_u4<D, BK, 128, SPARSE, HYBRID_UVA>(Vc, Vs, kv_stride, sc_stride, kv_h, ring, s_cell, k0, r_end, s_KV, s_KVd, tid, uva, hot_lo);
        __syncthreads();

        // ---- Phase 5: PV via ldmatrix.x4 + native u8*s8 mma.m8n8k16 ----
        if (active) {
            const int8_t* v_wbase = s_KV + (warp * DT) * 128;
#pragma unroll
            for (int sb = 0; sb < SB; ++sb) {
                const float ps00 = p00 * s_KVd[w_k0 + 2 * t + 0][sb];
                const float ps01 = p01 * s_KVd[w_k0 + 2 * t + 1][sb];
                const float ps10 = p10 * s_KVd[w_k0 + 8 + 2 * t + 0][sb];
                const float ps11 = p11 * s_KVd[w_k0 + 8 + 2 * t + 1][sb];
                float pmax = fmaxf(fmaxf(ps00, ps01), fmaxf(ps10, ps11));
                pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
                pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
                const float pinv = (pmax > 0.f) ? (255.0f / pmax) : 0.0f;
                const uint32_t p_loc = pack4_u8(
                    __float2int_rn(ps00 * pinv), __float2int_rn(ps01 * pinv),
                    __float2int_rn(ps10 * pinv), __float2int_rn(ps11 * pinv));
                const uint32_t v_lo = __shfl_sync(0xffffffffu, p_loc, src_lo);
                const uint32_t v_hi = __shfl_sync(0xffffffffu, p_loc, src_hi);
                const uint32_t pa = (t < 2) ? __byte_perm(v_lo, v_hi, 0x5410) : __byte_perm(v_lo, v_hi, 0x7632);

                uint32_t vb0, vb1, vb2, vb3;
                const int dt_ld = sb * 4 + (lane >> 3);
                ldmatrix_x4(vb0, vb1, vb2, vb3, v_wbase + dt_ld * 128 + (lane & 7) * 16);

                const float psc = pmax * (1.0f / 255.0f);
                int c0 = 0, c1 = 0; mma_m8n8k16_u8s8(c0, c1, pa, vb0);
                o_acc[sb * 4 + 0][0] = fmaf((float) c0, psc, o_acc[sb * 4 + 0][0]);
                o_acc[sb * 4 + 0][1] = fmaf((float) c1, psc, o_acc[sb * 4 + 0][1]);
                c0 = 0; c1 = 0; mma_m8n8k16_u8s8(c0, c1, pa, vb1);
                o_acc[sb * 4 + 1][0] = fmaf((float) c0, psc, o_acc[sb * 4 + 1][0]);
                o_acc[sb * 4 + 1][1] = fmaf((float) c1, psc, o_acc[sb * 4 + 1][1]);
                c0 = 0; c1 = 0; mma_m8n8k16_u8s8(c0, c1, pa, vb2);
                o_acc[sb * 4 + 2][0] = fmaf((float) c0, psc, o_acc[sb * 4 + 2][0]);
                o_acc[sb * 4 + 2][1] = fmaf((float) c1, psc, o_acc[sb * 4 + 2][1]);
                c0 = 0; c1 = 0; mma_m8n8k16_u8s8(c0, c1, pa, vb3);
                o_acc[sb * 4 + 3][0] = fmaf((float) c0, psc, o_acc[sb * 4 + 3][0]);
                o_acc[sb * 4 + 3][1] = fmaf((float) c1, psc, o_acc[sb * 4 + 3][1]);
            }
        }
        __syncthreads();
    }

    // ---- Final 4-warp online merge in s_KV (2 halves of D, zero extra SMEM!) ----
    if (t == 0) { s_wm[warp][g] = m_acc; s_wl[warp][g] = l_acc; }
    __syncthreads();

    float* s_o = reinterpret_cast<float*>(s_KV);
    const float m_tot = fmaxf(fmaxf(s_wm[0][g], s_wm[1][g]), fmaxf(s_wm[2][g], s_wm[3][g]));
    const float w_scale = (m_acc > -1e30f && m_tot > -1e30f) ? exp2f(m_acc - m_tot) : 0.0f;

    constexpr int HALF_D  = D / 2;
    constexpr int HALF_DT = DT / 2;
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        float* s_half = s_o + warp * (8 * HALF_D);
#pragma unroll
        for (int dt = 0; dt < HALF_DT; ++dt) {
            const int d_off = dt * 8 + 2 * t;
            s_half[g * HALF_D + d_off + 0] = o_acc[half * HALF_DT + dt][0] * w_scale;
            s_half[g * HALF_D + d_off + 1] = o_acc[half * HALF_DT + dt][1] * w_scale;
        }
        __syncthreads();
        for (int i = tid; i < nq * HALF_D; i += 128) {
            const int qr = i / HALF_D;
            const int dc = i % HALF_D;
            const float sum = s_o[0 * 8 * HALF_D + i] + s_o[1 * 8 * HALF_D + i] +
                              s_o[2 * 8 * HALF_D + i] + s_o[3 * 8 * HALF_D + i];
            const int tok = SPARSE ? qi_sp : (qr / G);
            const int hd  = SPARSE ? qr    : (qr % G);
            const size_t h_idx = ((size_t) split * M + tok) * n_head + (size_t) kv_h * G + hd;
            O_part[h_idx * D + half * HALF_D + dc] = sum;
        }
        __syncthreads();
    }
    if (tid < nq) {
        const int qr = tid;
        const float mt = fmaxf(fmaxf(s_wm[0][qr], s_wm[1][qr]), fmaxf(s_wm[2][qr], s_wm[3][qr]));
        float lt = 0.0f;
#pragma unroll
        for (int w = 0; w < 4; ++w)
            if (s_wm[w][qr] > -1e30f && mt > -1e30f) lt += s_wl[w][qr] * exp2f(s_wm[w][qr] - mt);
        const int tok = SPARSE ? qi_sp : (qr / G);
        const int hd  = SPARSE ? qr    : (qr % G);
        const size_t h_idx = ((size_t) split * M + tok) * n_head + (size_t) kv_h * G + hd;
        ML_part[h_idx * 2 + 0] = mt;
        ML_part[h_idx * 2 + 1] = lt;
    }
}

// ============================================================================
// Kernel B: Multi-Tile (nq = 9..64) Dense Flash-Decode with Warp-Split-D2 for D=256!
//   - Q_CTA = 32 (4 M_tile=8 tiles per CTA); grid_z = (nq + 31) / 32 (1 for M<=4, 2 for M=5..8)
//   - D=256: D_WARPS = 2 -> 8 warps (256 threads), each warp handles 128 dims (o_acc[16][2] = 32 regs!)
//   - D=128/64: D_WARPS = 1 -> 4 warps (128 threads), o_acc <= 32 regs!
//   - SMEM <= 30.2 KiB -> 2 CTAs/SM, ~110-128 regs, STRICT 0 B STACK && 0 B LOCAL && 0 LDL && 0 STL!
// ============================================================================
template <int D>
__global__ void __launch_bounds__((D == 256) ? 256 : 128, (D == 64) ? 4 : 2)
fdec_int8tc_multi_dense_kernel(
    const float* __restrict__ Q,
    const int8_t* __restrict__ Kc, const uint16_t* __restrict__ Ks,
    const int8_t* __restrict__ Vc, const uint16_t* __restrict__ Vs,
    size_t kv_stride, size_t sc_stride,
    long long pos, const long long* __restrict__ at,
    float* __restrict__ O_part, float* __restrict__ ML_part,
    int M, int n_head, int kv_heads, int G, int n_splits, float scale_log2e, bool whole, int ring) {
    static_assert(D == 64 || D == 128 || D == 256);
    constexpr int Q_CTA   = 32;                    // 4 tiles of 8 Q rows
    constexpr int QTILES  = 4;
    constexpr int D_WARPS = (D == 256) ? 2 : 1;
    constexpr int NW      = QTILES * D_WARPS;      // 8 (D=256) or 4 (D=128/64)
    constexpr int NT      = NW * 32;               // 256 or 128
    constexpr int SB      = D / 32;                // 8, 4, or 2
    constexpr int SB_W    = SB / D_WARPS;          // 4, 4, or 2
    constexpr int DT      = D / 8;                 // 32, 16, or 8
    constexpr int DT_W    = DT / D_WARPS;          // 16, 16, or 8 (o_acc <= 32 floats ALWAYS!)
    constexpr int BK      = 32;                    // 32 keys/step

    // SMEM for D=256: Qhi(8K) + Qlo(8K) + Qd(1K) + KV(8K) + KVd(1K) + S(4K) + misc(256B) = 30.25 KiB <= 32 KiB!
    __shared__ alignas(16) int8_t s_Qhi[Q_CTA][D];
    __shared__ alignas(16) int8_t s_Qlo[Q_CTA][D];
    __shared__ alignas(16) float  s_Qd[Q_CTA][SB];
    __shared__ alignas(16) int8_t s_KV[BK * D];
    __shared__ alignas(16) float  s_KVd[BK][SB];
    __shared__ float s_S[D_WARPS == 2 ? QTILES : 1][D_WARPS == 2 ? 8 : 1][D_WARPS == 2 ? BK : 1];
    __shared__ float s_alpha[D_WARPS == 2 ? QTILES : 1][D_WARPS == 2 ? 8 : 1];
    __shared__ int   s_qend[Q_CTA];

    const int tid  = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g    = lane >> 2;
    const int t    = lane & 3;

    const int qt = (D_WARPS == 2) ? (warp >> 1) : warp;   // 0..3 Q-tile
    const int dh = (D_WARPS == 2) ? (warp & 1)  : 0;      // 0..1 D-half

    const int split = blockIdx.x;
    const int kv_h  = blockIdx.y;
    const int q_blk = blockIdx.z;
    const int qr_off = q_blk * Q_CTA;
    const int nq     = M * G;

    const long long bp = at ? *at : pos;
    const int base_pos_i = (int) bp;
    const int total_keys = base_pos_i + M;

    const int keys_per_split = ((total_keys + n_splits - 1) / n_splits + 31) & ~31;
    const int r_begin = split * keys_per_split;
    const int r_end   = min(total_keys, r_begin + keys_per_split);

    if (r_begin >= r_end) {
        if (tid < Q_CTA) {
            const int qr = qr_off + tid;
            if (qr < nq) {
                const int tok = qr / G, hd = qr % G;
                const size_t h_idx = ((size_t) split * M + tok) * n_head + (size_t) kv_h * G + hd;
                ML_part[h_idx * 2 + 0] = -INFINITY;
                ML_part[h_idx * 2 + 1] = 0.0f;
            }
        }
        return;
    }

    // 1. 2-slice 14-bit quantization of Q[Q_CTA, D] + causal limits
    if (tid < Q_CTA) {
        const int qr = qr_off + tid;
        const int tok = qr / G;
        s_qend[tid] = (qr < nq) ? (whole ? total_keys : (base_pos_i + tok + 1)) : 0;
    }
    for (int idx = warp; idx < Q_CTA * SB; idx += NW) {
        const int ql = idx / SB;
        const int sb = idx % SB;
        const int qr = qr_off + ql;
        float v = 0.0f;
        if (qr < nq) {
            const int tok = qr / G, hd = qr % G;
            v = Q[((size_t) tok * n_head + (size_t) kv_h * G + hd) * D + sb * 32 + lane];
        }
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dq  = (amax > 0.f) ? (amax / 127.0f) : 0.0f;
        const float inv = (amax > 0.f) ? (127.0f / amax) : 0.0f;
        const float scaled = v * inv;
        const int qhi = (amax > 0.f) ? __float2int_rn(scaled) : 0;
        const float rem = (scaled - (float) qhi) * 128.0f;
        const int qlo = (amax > 0.f) ? max(-127, min(127, __float2int_rn(rem))) : 0;
        s_Qhi[ql][sb * 32 + lane] = (int8_t) qhi;
        s_Qlo[ql][sb * 32 + lane] = (int8_t) qlo;
        if (lane == 0) s_Qd[ql][sb] = dq;
    }
    __syncthreads();

    float m_acc = -INFINITY;
    float l_acc = 0.0f;
    float o_acc[DT_W][2];
#pragma unroll
    for (int dt = 0; dt < DT_W; ++dt) { o_acc[dt][0] = 0.0f; o_acc[dt][1] = 0.0f; }

    const int q_base  = qt * 8;
    const int sb_base = dh * SB_W;
    const int q_end   = s_qend[q_base + g];
    const int src_lo  = (lane & ~3) | ((t & 1) * 2);
    const int src_hi  = src_lo + 1;
    const int kl01    = ((lane >> 4) * 8) + (lane & 7);
    const int kh_ld   = ((lane >> 3) & 1) * 16;

    for (int k0 = r_begin; k0 < r_end; k0 += BK) {
        // ---- Phase 1: Load K[32, D] (uint4 LDG.E.128) + Ks ----
        const int total_u4 = (BK * D) >> 4;
        for (int i = tid; i < total_u4; i += NT) {
            const int kl = (i << 4) / D;
            const int d0 = (i << 4) % D;
            const int gk = k0 + kl;
            const int row_idx = (gk < r_end) ? (ring > 0 ? (gk % ring) : gk) : -1;
            const uint4 v = (row_idx >= 0)
                ? *reinterpret_cast<const uint4*>(Kc + (size_t) row_idx * kv_stride + (size_t) kv_h * D + d0)
                : make_uint4(0, 0, 0, 0);
            reinterpret_cast<uint4*>(s_KV)[i] = v;
        }
        for (int i = tid; i < BK * SB; i += NT) {
            const int kl = i / SB;
            const int sb = i % SB;
            const int gk = k0 + kl;
            const int row_idx = (gk < r_end) ? (ring > 0 ? (gk % ring) : gk) : -1;
            s_KVd[kl][sb] = (row_idx >= 0) ? h16_to_f32(Ks[(size_t) row_idx * sc_stride + (size_t) kv_h * SB + sb]) : 0.0f;
        }
        __syncthreads();

        // ---- Phase 2: 2-Slice QK^T over warp's SB_W subblocks ----
        float s[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
#pragma unroll 1
        for (int sbi = 0; sbi < SB_W; ++sbi) {
            const int sb = sb_base + sbi;
            const float qd = s_Qd[q_base + g][sb];
            uint32_t qh0, qh1, ql0, ql1, kb0, kb1, kb2, kb3;
            const int q_off = sb * 32 + kh_ld;
            ldmatrix_x2(qh0, qh1, &s_Qhi[q_base + (lane & 7)][q_off]);
            ldmatrix_x2(ql0, ql1, &s_Qlo[q_base + (lane & 7)][q_off]);
            constexpr float kLo = 1.0f / 128.0f;

            // Keys 0..15
            ldmatrix_x4(kb0, kb1, kb2, kb3, s_KV + kl01 * D + sb * 32 + kh_ld);
            int h0 = 0, h1 = 0, h2 = 0, h3 = 0, l0 = 0, l1 = 0, l2 = 0, l3 = 0;
            mma_m8n8k16_s8s8(h0, h1, qh0, kb0); mma_m8n8k16_s8s8(h0, h1, qh1, kb1);
            mma_m8n8k16_s8s8(h2, h3, qh0, kb2); mma_m8n8k16_s8s8(h2, h3, qh1, kb3);
            mma_m8n8k16_s8s8(l0, l1, ql0, kb0); mma_m8n8k16_s8s8(l0, l1, ql1, kb1);
            mma_m8n8k16_s8s8(l2, l3, ql0, kb2); mma_m8n8k16_s8s8(l2, l3, ql1, kb3);
            s[0][0] = fmaf(fmaf((float) l0, kLo, (float) h0), qd * s_KVd[0  + 2 * t + 0][sb], s[0][0]);
            s[0][1] = fmaf(fmaf((float) l1, kLo, (float) h1), qd * s_KVd[0  + 2 * t + 1][sb], s[0][1]);
            s[1][0] = fmaf(fmaf((float) l2, kLo, (float) h2), qd * s_KVd[8  + 2 * t + 0][sb], s[1][0]);
            s[1][1] = fmaf(fmaf((float) l3, kLo, (float) h3), qd * s_KVd[8  + 2 * t + 1][sb], s[1][1]);

            // Keys 16..31
            ldmatrix_x4(kb0, kb1, kb2, kb3, s_KV + (16 + kl01) * D + sb * 32 + kh_ld);
            h0 = 0; h1 = 0; h2 = 0; h3 = 0; l0 = 0; l1 = 0; l2 = 0; l3 = 0;
            mma_m8n8k16_s8s8(h0, h1, qh0, kb0); mma_m8n8k16_s8s8(h0, h1, qh1, kb1);
            mma_m8n8k16_s8s8(h2, h3, qh0, kb2); mma_m8n8k16_s8s8(h2, h3, qh1, kb3);
            mma_m8n8k16_s8s8(l0, l1, ql0, kb0); mma_m8n8k16_s8s8(l0, l1, ql1, kb1);
            mma_m8n8k16_s8s8(l2, l3, ql0, kb2); mma_m8n8k16_s8s8(l2, l3, ql1, kb3);
            s[2][0] = fmaf(fmaf((float) l0, kLo, (float) h0), qd * s_KVd[16 + 2 * t + 0][sb], s[2][0]);
            s[2][1] = fmaf(fmaf((float) l1, kLo, (float) h1), qd * s_KVd[16 + 2 * t + 1][sb], s[2][1]);
            s[3][0] = fmaf(fmaf((float) l2, kLo, (float) h2), qd * s_KVd[24 + 2 * t + 0][sb], s[3][0]);
            s[3][1] = fmaf(fmaf((float) l3, kLo, (float) h3), qd * s_KVd[24 + 2 * t + 1][sb], s[3][1]);
        }

        // ---- Phase 3: Cross-D-half score sum (D=256 only) + Online FP32 Softmax + Load V ----
        float p[4][2] = {{0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}, {0.f, 0.f}};
        if constexpr (D_WARPS == 2) {
            if (dh == 1) {
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    s_S[qt][g][kt * 8 + 2 * t + 0] = s[kt][0];
                    s_S[qt][g][kt * 8 + 2 * t + 1] = s[kt][1];
                }
            }
            __syncthreads();  // K reads done by all warps & dh=1 partial scores ready!
            if (dh == 0) {
                const int eff_end = min(r_end, q_end);
                float m_loc = -INFINITY;
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    const int rk0 = k0 + kt * 8 + 2 * t;
                    const float sum0 = s[kt][0] + s_S[qt][g][kt * 8 + 2 * t + 0];
                    const float sum1 = s[kt][1] + s_S[qt][g][kt * 8 + 2 * t + 1];
                    s[kt][0] = (rk0 + 0 < eff_end) ? (sum0 * scale_log2e) : -INFINITY;
                    s[kt][1] = (rk0 + 1 < eff_end) ? (sum1 * scale_log2e) : -INFINITY;
                    m_loc = fmaxf(m_loc, fmaxf(s[kt][0], s[kt][1]));
                }
                m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, 1));
                m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, 2));
                const float m_new = fmaxf(m_acc, m_loc);
                float alpha = 1.0f;
                if (m_new > -1e30f) {
                    alpha = (m_acc > -1e30f) ? exp2f(m_acc - m_new) : 0.0f;
                    float l_loc = 0.0f;
#pragma unroll
                    for (int kt = 0; kt < 4; ++kt) {
                        p[kt][0] = exp2f(s[kt][0] - m_new);
                        p[kt][1] = exp2f(s[kt][1] - m_new);
                        l_loc += p[kt][0] + p[kt][1];
                    }
                    l_loc += __shfl_xor_sync(0xffffffffu, l_loc, 1);
                    l_loc += __shfl_xor_sync(0xffffffffu, l_loc, 2);
                    l_acc = l_acc * alpha + l_loc;
                    m_acc = m_new;
                }
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    s_S[qt][g][kt * 8 + 2 * t + 0] = p[kt][0];
                    s_S[qt][g][kt * 8 + 2 * t + 1] = p[kt][1];
                }
                if (t == 0) s_alpha[qt][g] = alpha;
#pragma unroll
                for (int dt = 0; dt < DT_W; ++dt) {
                    o_acc[dt][0] *= alpha;
                    o_acc[dt][1] *= alpha;
                }
            }
            // Both dh=0 and dh=1 load V into s_KV (disjoint from s_S!), sharing one single barrier!
            load_v_transposed_u4<D, BK, NT, false>(Vc, Vs, kv_stride, sc_stride, kv_h, ring, nullptr, k0, r_end, s_KV, s_KVd, tid);
            __syncthreads();
            if (dh == 1) {
                const float alpha = s_alpha[qt][g];
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    p[kt][0] = s_S[qt][g][kt * 8 + 2 * t + 0];
                    p[kt][1] = s_S[qt][g][kt * 8 + 2 * t + 1];
                }
#pragma unroll
                for (int dt = 0; dt < DT_W; ++dt) {
                    o_acc[dt][0] *= alpha;
                    o_acc[dt][1] *= alpha;
                }
            }
        } else {
            const int eff_end = min(r_end, q_end);
            float m_loc = -INFINITY;
#pragma unroll
            for (int kt = 0; kt < 4; ++kt) {
                const int rk0 = k0 + kt * 8 + 2 * t;
                s[kt][0] = (rk0 + 0 < eff_end) ? (s[kt][0] * scale_log2e) : -INFINITY;
                s[kt][1] = (rk0 + 1 < eff_end) ? (s[kt][1] * scale_log2e) : -INFINITY;
                m_loc = fmaxf(m_loc, fmaxf(s[kt][0], s[kt][1]));
            }
            m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, 1));
            m_loc = fmaxf(m_loc, __shfl_xor_sync(0xffffffffu, m_loc, 2));
            const float m_new = fmaxf(m_acc, m_loc);
            if (m_new > -1e30f) {
                const float alpha = (m_acc > -1e30f) ? exp2f(m_acc - m_new) : 0.0f;
                float l_loc = 0.0f;
#pragma unroll
                for (int kt = 0; kt < 4; ++kt) {
                    p[kt][0] = exp2f(s[kt][0] - m_new);
                    p[kt][1] = exp2f(s[kt][1] - m_new);
                    l_loc += p[kt][0] + p[kt][1];
                }
                l_loc += __shfl_xor_sync(0xffffffffu, l_loc, 1);
                l_loc += __shfl_xor_sync(0xffffffffu, l_loc, 2);
                l_acc = l_acc * alpha + l_loc;
                m_acc = m_new;
#pragma unroll
                for (int dt = 0; dt < DT_W; ++dt) {
                    o_acc[dt][0] *= alpha;
                    o_acc[dt][1] *= alpha;
                }
            }
            __syncthreads();
            load_v_transposed_u4<D, BK, NT, false>(Vc, Vs, kv_stride, sc_stride, kv_h, ring, nullptr, k0, r_end, s_KV, s_KVd, tid);
            __syncthreads();
        }

        // ---- Phase 5: PV via ldmatrix.x4 + native u8*s8 mma.m8n8k16 (per-16-key pmax, 0 STACK!) ----
#pragma unroll
        for (int sbi = 0; sbi < SB_W; ++sbi) {
            const int sb = sb_base + sbi;
            const int dt_ld = sb * 4 + (lane >> 3);
#pragma unroll
            for (int kh = 0; kh < 2; ++kh) {
                const int kbase = kh * 16;
                const float ps00 = p[kh * 2 + 0][0] * s_KVd[kbase + 0 + 2 * t + 0][sb];
                const float ps01 = p[kh * 2 + 0][1] * s_KVd[kbase + 0 + 2 * t + 1][sb];
                const float ps10 = p[kh * 2 + 1][0] * s_KVd[kbase + 8 + 2 * t + 0][sb];
                const float ps11 = p[kh * 2 + 1][1] * s_KVd[kbase + 8 + 2 * t + 1][sb];
                float pmax = fmaxf(fmaxf(ps00, ps01), fmaxf(ps10, ps11));
                pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 1));
                pmax = fmaxf(pmax, __shfl_xor_sync(0xffffffffu, pmax, 2));
                const float pinv = (pmax > 0.f) ? (255.0f / pmax) : 0.0f;
                const uint32_t p_loc = pack4_u8(
                    __float2int_rn(ps00 * pinv), __float2int_rn(ps01 * pinv),
                    __float2int_rn(ps10 * pinv), __float2int_rn(ps11 * pinv));
                const uint32_t v_lo = __shfl_sync(0xffffffffu, p_loc, src_lo);
                const uint32_t v_hi = __shfl_sync(0xffffffffu, p_loc, src_hi);
                const uint32_t pa = (t < 2) ? __byte_perm(v_lo, v_hi, 0x5410) : __byte_perm(v_lo, v_hi, 0x7632);

                uint32_t vb0, vb1, vb2, vb3;
                ldmatrix_x4(vb0, vb1, vb2, vb3, s_KV + (kh * DT + dt_ld) * 128 + (lane & 7) * 16);

                const float psc = pmax * (1.0f / 255.0f);
                int c0 = 0, c1 = 0; mma_m8n8k16_u8s8(c0, c1, pa, vb0);
                o_acc[sbi * 4 + 0][0] = fmaf((float) c0, psc, o_acc[sbi * 4 + 0][0]);
                o_acc[sbi * 4 + 0][1] = fmaf((float) c1, psc, o_acc[sbi * 4 + 0][1]);
                c0 = 0; c1 = 0; mma_m8n8k16_u8s8(c0, c1, pa, vb1);
                o_acc[sbi * 4 + 1][0] = fmaf((float) c0, psc, o_acc[sbi * 4 + 1][0]);
                o_acc[sbi * 4 + 1][1] = fmaf((float) c1, psc, o_acc[sbi * 4 + 1][1]);
                c0 = 0; c1 = 0; mma_m8n8k16_u8s8(c0, c1, pa, vb2);
                o_acc[sbi * 4 + 2][0] = fmaf((float) c0, psc, o_acc[sbi * 4 + 2][0]);
                o_acc[sbi * 4 + 2][1] = fmaf((float) c1, psc, o_acc[sbi * 4 + 2][1]);
                c0 = 0; c1 = 0; mma_m8n8k16_u8s8(c0, c1, pa, vb3);
                o_acc[sbi * 4 + 3][0] = fmaf((float) c0, psc, o_acc[sbi * 4 + 3][0]);
                o_acc[sbi * 4 + 3][1] = fmaf((float) c1, psc, o_acc[sbi * 4 + 3][1]);
            }
        }
        __syncthreads();
    }

    // Store partial split output directly from registers!
    const int qr = qr_off + q_base + g;
    if (qr < nq) {
        const int tok = qr / G, hd = qr % G;
        const size_t h_idx = ((size_t) split * M + tok) * n_head + (size_t) kv_h * G + hd;
        float* dst = O_part + h_idx * D + dh * (DT_W * 8);
#pragma unroll
        for (int dt = 0; dt < DT_W; ++dt) {
            dst[dt * 8 + 2 * t + 0] = o_acc[dt][0];
            dst[dt * 8 + 2 * t + 1] = o_acc[dt][1];
        }
        if (dh == 0 && t == 0) {
            ML_part[h_idx * 2 + 0] = m_acc;
            ML_part[h_idx * 2 + 1] = l_acc;
        }
    }
}

// ============================================================================
// Stage 2: Split-KV Online Reduction Kernel (supports optional natural-log ml_out)
// ============================================================================
template <int D>
__global__ void __launch_bounds__(D)
fdec_int8tc_reduce_kernel(
    const float* __restrict__ O_part,
    const float* __restrict__ ML_part,
    float* __restrict__ out,
    float* __restrict__ ml_out,
    int M, int n_head, int n_splits) {
    const int h   = blockIdx.x;
    const int tok = blockIdx.y;
    const int d   = threadIdx.x;
    const size_t stride_h = (size_t) M * n_head;
    const size_t base_h   = (size_t) tok * n_head + h;

    float m_max = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        const float ms = ML_part[((size_t) s * stride_h + base_h) * 2 + 0];
        m_max = fmaxf(m_max, ms);
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t idx = (size_t) s * stride_h + base_h;
        const float ms = ML_part[idx * 2 + 0];
        if (ms > -1e30f && m_max > -1e30f) {
            const float w = exp2f(ms - m_max);
            l_sum += ML_part[idx * 2 + 1] * w;
            o_sum = fmaf(O_part[idx * D + d], w, o_sum);
        }
    }
    if (ml_out && d == 0) {
        ml_out[base_h * 2 + 0] = (m_max > -1e30f) ? (m_max * kLn2) : -INFINITY;
        ml_out[base_h * 2 + 1] = l_sum;
    }
    out[base_h * D + d] = (l_sum > 0.f) ? (o_sum / l_sum) : 0.0f;
}

// Shale v0.5 D6-B (bit 2): Fused Split-KV online reduction + optional sigmoid output gate + inline Q8_1 quantization.
// Eliminates standalone q4_mul_sigmoid_q8_1_kernel (or native_quantize_q8_1) launch and FP32 att_ DRAM round-trip.
// 0 B SMEM, 0 B STACK, 0 B LOCAL, 0-ULP identical to reduce + mul_sigmoid + q8_1_quant.
template <int D, bool HAS_GATE>
__global__ void __launch_bounds__(D)
fdec_int8tc_reduce_gated_q8_kernel(
    const float* __restrict__ O_part,
    const float* __restrict__ ML_part,
    float* __restrict__ out,
    float* __restrict__ ml_out,
    const float* __restrict__ gate_qg,
    FdecQ81Block* __restrict__ q8_out,
    int M, int n_head, int n_splits) {
    static_assert(D >= 32 && (D % 32) == 0);
    const int h   = (int) blockIdx.x;
    const int tok = (int) blockIdx.y;
    const int d   = (int) threadIdx.x;
    const size_t stride_h = (size_t) M * (size_t) n_head;
    const size_t base_h   = (size_t) tok * (size_t) n_head + (size_t) h;

    float m_max = -INFINITY;
    for (int s = 0; s < n_splits; ++s) {
        const float ms = ML_part[((size_t) s * stride_h + base_h) * 2 + 0];
        m_max = fmaxf(m_max, ms);
    }
    float l_sum = 0.0f;
    float o_sum = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const size_t idx = (size_t) s * stride_h + base_h;
        const float ms = ML_part[idx * 2 + 0];
        if (ms > -1e30f && m_max > -1e30f) {
            const float w = exp2f(ms - m_max);
            l_sum += ML_part[idx * 2 + 1] * w;
            o_sum = fmaf(O_part[idx * D + d], w, o_sum);
        }
    }
    if (ml_out && d == 0) {
        ml_out[base_h * 2 + 0] = (m_max > -1e30f) ? (m_max * kLn2) : -INFINITY;
        ml_out[base_h * 2 + 1] = l_sum;
    }
    float val = (l_sum > 0.f) ? (o_sum / l_sum) : 0.0f;
    if (out) out[base_h * D + d] = val;

    if constexpr (HAS_GATE) {
        const size_t g_i = base_h * (size_t) (2 * D) + (size_t) D + (size_t) d;
        val *= 1.0f / (1.0f + expf(-gate_qg[g_i]));
    }

    float amax = fabsf(val);
    float sum  = val;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        sum += __shfl_xor_sync(0xffffffffu, sum, off);
    }
    const float qd = pt10::kernels::q8_1_finite(pt10::kernels::q81_div(amax, 127.0f));
    const int8_t q = pt10::kernels::q8_1_quant(val, qd, amax);
    const size_t blk_i = base_h * (size_t) (D >> 5) + (size_t) (d >> 5);
    q8_out[blk_i].qs[d & 31] = q;
    if ((d & 31) == 0) {
        q8_out[blk_i].ds = pt10::kernels::q8_1_ds(qd, sum);
    }
}

template <int D>
void configure_carveout_if_not_capturing(cudaStream_t s) {
    static bool configured = false;
    if (configured) return;
    cudaStreamCaptureStatus st = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(s, &st) == cudaSuccess && st != cudaStreamCaptureStatusNone) return;
    static std::once_flag flag;
    std::call_once(flag, []() {
        cudaFuncSetAttribute(fdec_int8tc_1tile_kernel<D, false, false>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(fdec_int8tc_1tile_kernel<D, true, false>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(fdec_int8tc_1tile_kernel<D, true, true>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaFuncSetAttribute(fdec_int8tc_multi_dense_kernel<D>,         cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
        configured = true;
    });
}

void ck_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "fdec_int8tc_sm75 (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

template <int D>
bool launch_dense_dim(const float* q, KvQ8 kq8, KvQ8 vq8, int64_t pos, int n,
                      const long long* at, int room, float* out,
                      int n_head, int kv_heads, int G, float scale,
                      float* scratch, size_t scratch_floats, cudaStream_t s,
                      bool whole, float* ml_out, int ring,
                      void* q8_out, const float* gate_qg) {
    configure_carveout_if_not_capturing<D>(s);
    const int nq = n * G;
    const size_t kv_stride = kq8.rs ? kq8.rs : (size_t) kv_heads * D;
    const size_t sc_stride = kq8.ss ? kq8.ss : (kv_stride >> 5);
    const int d6b = fdec_d6b_v05_mask();
    const bool split_opt = (d6b & 2) != 0;
    const bool fuse_q8   = (d6b & 4) != 0 && q8_out != nullptr && !ml_out;
    // Use actual pos+n when known; in Whole-Trunk Graph (at != nullptr) dense path typically covers <= 2048 keys
    // (QSA takes over > 2048) or up to room for pure-dense models.
    const int cur_rows = std::max(1, (int) (pos + n));
    const int est_rows = at
        ? (split_opt ? std::max(cur_rows, std::min(std::max(512, room), 4096))
                     : std::min(std::max(cur_rows, 512), std::max(512, room)))
        : cur_rows;
    const size_t per_split_floats = (size_t) n * n_head * (size_t) (D + 2);
    const size_t budget = std::min(scratch_floats, (size_t) kMaxSplitBudgetFloats);
    const int max_splits_mem = (int) (budget / per_split_floats);
    if (max_splits_mem < 1) return false;

    const float scale_log2e = scale * kLog2E;

    auto launch_reduce = [&](float* O_part, float* ML_part, int n_splits) {
        if (fuse_q8) {
            if (gate_qg) {
                fdec_int8tc_reduce_gated_q8_kernel<D, true><<<dim3(n_head, n), D, 0, s>>>(
                    O_part, ML_part, out, ml_out, gate_qg, static_cast<FdecQ81Block*>(q8_out), n, n_head, n_splits);
            } else {
                fdec_int8tc_reduce_gated_q8_kernel<D, false><<<dim3(n_head, n), D, 0, s>>>(
                    O_part, ML_part, out, ml_out, nullptr, static_cast<FdecQ81Block*>(q8_out), n, n_head, n_splits);
            }
        } else {
            fdec_int8tc_reduce_kernel<D><<<dim3(n_head, n), D, 0, s>>>(O_part, ML_part, out, ml_out, n, n_head, n_splits);
        }
    };

    if (nq <= 8) {
        const int target_ctas = 136;
        // Aim for >= 64 keys/split so all 4 warps (BK=64) stay active
        const int max_by_len  = std::max(1, est_rows / 64);
        const int cap_short   = split_opt ? ((est_rows <= 2048) ? 16 : 34) : ((est_rows <= 2048) ? 8 : 34);
        const int n_splits = std::max(1, std::min({max_splits_mem, std::max(1, target_ctas / kv_heads), max_by_len, cap_short}));
        float* O_part  = scratch;
        float* ML_part = scratch + (size_t) n_splits * n * n_head * D;
        fdec_int8tc_1tile_kernel<D, false><<<dim3(n_splits, kv_heads, 1), 128, 0, s>>>(
            q, kq8.codes, kq8.scales, vq8.codes, vq8.scales, kv_stride, sc_stride,
            (long long) pos, at, nullptr, 0, nullptr,
            O_part, ML_part, n, n_head, kv_heads, G, n_splits, scale_log2e, whole, ring);
        launch_reduce(O_part, ML_part, n_splits);
        ck_launch("dense_1tile");
        return true;
    } else {
        const int q_blks = (nq + 31) / 32;
        const int denom = kv_heads * q_blks;
        int n_splits = 1;
        if (split_opt) {
            // Shale v0.5 D6-B (bit 1): multi_dense uses BK=32; fill all 68 SMs (1 wave <= 4096 keys, 2 waves > 4096)
            // while keeping O_part <= 2.24 MiB inside L2 cache.
            const int target_ctas = (est_rows > 4096) ? 136 : 68;
            const int max_by_len  = std::max(1, (est_rows + 31) / 32);
            const int cap_splits  = (est_rows > 4096) ? 48 : 34;
            n_splits = std::max(1, std::min({max_splits_mem, std::max(1, target_ctas / denom), max_by_len, cap_splits}));
        } else {
            const int target_ctas = 136;
            const int max_by_len  = std::max(1, est_rows / 64);
            const int cap_short   = (est_rows <= 2048) ? 8 : 34;
            n_splits = std::max(1, std::min({max_splits_mem, std::max(1, target_ctas / denom), max_by_len, cap_short}));
        }
        constexpr int NT = (D == 256) ? 256 : 128;
        float* O_part  = scratch;
        float* ML_part = scratch + (size_t) n_splits * n * n_head * D;
        fdec_int8tc_multi_dense_kernel<D><<<dim3(n_splits, kv_heads, q_blks), NT, 0, s>>>(
            q, kq8.codes, kq8.scales, vq8.codes, vq8.scales, kv_stride, sc_stride,
            (long long) pos, at, O_part, ML_part, n, n_head, kv_heads, G, n_splits, scale_log2e, whole, ring);
        launch_reduce(O_part, ML_part, n_splits);
        ck_launch("dense_multi");
        return true;
    }
}

template <int D>
bool launch_sparse_dim(const float* q, KvQ8 kq8, KvQ8 vq8,
                       const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                       float* out, float* scratch, size_t scratch_floats,
                       int n_head, int kv_heads, int G, int rows, float scale,
                       int ring, cudaStream_t s,
                       int64_t pos, const long long* at, int hot_margin,
                       void* q8_out, const float* gate_qg) {
    configure_carveout_if_not_capturing<D>(s);
    const size_t kv_stride = kq8.rs ? kq8.rs : (size_t) kv_heads * D;
    const size_t sc_stride = kq8.ss ? kq8.ss : (kv_stride >> 5);
    const size_t per_split_floats = (size_t) rows * n_head * (size_t) (D + 2);
    const size_t budget = std::min(scratch_floats, (size_t) kMaxSplitBudgetFloats);
    const int max_splits_mem = (int) (budget / per_split_floats);
    if (max_splits_mem < 1) return false;

    const int target_ctas = 136;
    const int denom = std::max(1, kv_heads * rows);
    const int max_by_cap = std::max(1, sel_cap / 128);  // >= 2 BK=64 iterations per CTA
    const int n_splits = std::max(1, std::min({max_splits_mem, std::max(4, target_ctas / denom), max_by_cap, 16}));
    const float scale_log2e = scale * kLog2E;

    const bool hybrid_uva = (kq8.h_codes && kq8.h_scales && vq8.h_codes && vq8.h_scales &&
                             ring > 0 && (ring & (ring - 1)) == 0);
    float* O_part  = scratch;
    float* ML_part = scratch + (size_t) n_splits * rows * n_head * D;
    if (hybrid_uva) {
        const size_t h_kv_stride = kq8.h_rs ? kq8.h_rs : (size_t) kv_heads * D;
        const size_t h_sc_stride = kq8.h_ss ? kq8.h_ss : (h_kv_stride >> 5);
        const UvaQsaDecParams uva{
            kq8.h_codes, kq8.h_scales, vq8.h_codes, vq8.h_scales,
            kq8.c_codes, kq8.c_scales, vq8.c_codes, vq8.c_scales,
            h_kv_stride, h_sc_stride, ring - 1, std::max(16, hot_margin)
        };
        fdec_int8tc_1tile_kernel<D, true, true><<<dim3(n_splits, kv_heads, rows), 128, 0, s>>>(
            q, kq8.codes, kq8.scales, vq8.codes, vq8.scales, kv_stride, sc_stride,
            (long long) pos, at, sel_ids, sel_cap, sel_count,
            O_part, ML_part, rows, n_head, kv_heads, G, n_splits, scale_log2e, true, ring, uva);
    } else {
        fdec_int8tc_1tile_kernel<D, true, false><<<dim3(n_splits, kv_heads, rows), 128, 0, s>>>(
            q, kq8.codes, kq8.scales, vq8.codes, vq8.scales, kv_stride, sc_stride,
            0, nullptr, sel_ids, sel_cap, sel_count,
            O_part, ML_part, rows, n_head, kv_heads, G, n_splits, scale_log2e, true, ring);
    }
    const bool fuse_q8 = (fdec_d6b_v05_mask() & 4) != 0 && q8_out != nullptr;
    if (fuse_q8) {
        if (gate_qg) {
            fdec_int8tc_reduce_gated_q8_kernel<D, true><<<dim3(n_head, rows), D, 0, s>>>(
                O_part, ML_part, out, nullptr, gate_qg, static_cast<FdecQ81Block*>(q8_out), rows, n_head, n_splits);
        } else {
            fdec_int8tc_reduce_gated_q8_kernel<D, false><<<dim3(n_head, rows), D, 0, s>>>(
                O_part, ML_part, out, nullptr, nullptr, static_cast<FdecQ81Block*>(q8_out), rows, n_head, n_splits);
        }
    } else {
        fdec_int8tc_reduce_kernel<D><<<dim3(n_head, rows), D, 0, s>>>(O_part, ML_part, out, nullptr, rows, n_head, n_splits);
    }
    ck_launch("sparse_qsa");
    return true;
}

}  // namespace

bool fdec_int8tc_available() {
    if (!fdec_int8tc_enabled()) return false;
    static int cached[16] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1};
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    if (cached[dev] < 0) {
        int maj = 0, min = 0;
        if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
            maj == 7 && min == 5) {
            cached[dev] = 1;
            configure_carveout_if_not_capturing<64>(nullptr);
            configure_carveout_if_not_capturing<128>(nullptr);
            configure_carveout_if_not_capturing<256>(nullptr);
        } else {
            cached[dev] = 0;
        }
    }
    return cached[dev] == 1;
}

bool fdec_q8_int8tc_sm75(const float* q, KvQ8 kq8, KvQ8 vq8, int64_t pos, int n,
                         const long long* at, int room, float* out,
                         int dim, int n_head, int kv_heads, float scale,
                         float* scratch, size_t scratch_floats, void* stream,
                         bool whole, float* ml_out, int ring,
                         void* q8_out, const float* gate_qg) {
    if (!fdec_int8tc_available()) return false;
    if (!q || !kq8.codes || !kq8.scales || !vq8.codes || !vq8.scales || (!out && !q8_out) || !scratch) return false;
    if (n <= 0 || n > 8 || kv_heads <= 0 || n_head <= 0 || (n_head % kv_heads) != 0) return false;
    if (kq8.rs != vq8.rs || kq8.ss != vq8.ss) return false;
    const int G = n_head / kv_heads;
    if (G != 1 && G != 2 && G != 4 && G != 8) return false;
    if (!at && pos + n <= 0) return false;
    const int64_t eff_len = at ? (int64_t) room : (pos + n);
    if (n == 1 && eff_len <= 2048) return false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    switch (dim) {
        case 64:  return launch_dense_dim<64> (q, kq8, vq8, pos, n, at, room, out, n_head, kv_heads, G, scale, scratch, scratch_floats, s, whole, ml_out, ring, q8_out, gate_qg);
        case 128: return launch_dense_dim<128>(q, kq8, vq8, pos, n, at, room, out, n_head, kv_heads, G, scale, scratch, scratch_floats, s, whole, ml_out, ring, q8_out, gate_qg);
        case 256: return launch_dense_dim<256>(q, kq8, vq8, pos, n, at, room, out, n_head, kv_heads, G, scale, scratch, scratch_floats, s, whole, ml_out, ring, q8_out, gate_qg);
        default:  return false;
    }
}

bool fdec_qsa_q8_int8tc_sm75(const float* q, KvQ8 kq8, KvQ8 vq8,
                             const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                             float* out, float* scratch, size_t scratch_floats,
                             int dim, int n_head, int kv_heads, int rows, float scale,
                             int ring, void* stream,
                             int64_t pos, const long long* at, int hot_margin,
                             void* q8_out, const float* gate_qg) {
    if (!fdec_int8tc_available()) return false;
    if (!q || !kq8.codes || !kq8.scales || !vq8.codes || !vq8.scales || !sel_ids || !sel_count || (!out && !q8_out) || !scratch) return false;
    if (rows <= 0 || rows > 16 || sel_cap <= 0 || kv_heads <= 0 || n_head <= 0 || (n_head % kv_heads) != 0) return false;
    if (rows == 1) return false;
    if (kq8.rs != vq8.rs || kq8.ss != vq8.ss) return false;
    const int G = n_head / kv_heads;
    if (G != 1 && G != 2 && G != 4 && G != 8) return false;
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    switch (dim) {
        case 64:  return launch_sparse_dim<64> (q, kq8, vq8, sel_ids, sel_cap, sel_count, out, scratch, scratch_floats, n_head, kv_heads, G, rows, scale, ring, s, pos, at, hot_margin, q8_out, gate_qg);
        case 128: return launch_sparse_dim<128>(q, kq8, vq8, sel_ids, sel_cap, sel_count, out, scratch, scratch_floats, n_head, kv_heads, G, rows, scale, ring, s, pos, at, hot_margin, q8_out, gate_qg);
        case 256: return launch_sparse_dim<256>(q, kq8, vq8, sel_ids, sel_cap, sel_count, out, scratch, scratch_floats, n_head, kv_heads, G, rows, scale, ring, s, pos, at, hot_margin, q8_out, gate_qg);
        default:  return false;
    }
}

}  // namespace pt10::kernels

#else  // HIP / Metal

namespace pt10::kernels {
bool fdec_int8tc_enabled() { return false; }
bool fdec_int8tc_available() { return false; }
bool fdec_q8_int8tc_sm75(const float*, KvQ8, KvQ8, int64_t, int, const long long*, int, float*,
                         int, int, int, float, float*, size_t, void*, bool, float*, int, void*, const float*) { return false; }
bool fdec_qsa_q8_int8tc_sm75(const float*, KvQ8, KvQ8, const int32_t*, int, const int32_t*,
                             float*, float*, size_t, int, int, int, int, float, int, void*,
                             int64_t, const long long*, int, void*, const float*) { return false; }
}  // namespace pt10::kernels

#endif
