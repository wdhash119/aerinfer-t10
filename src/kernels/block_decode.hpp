// SPDX-License-Identifier: Apache-2.0
// GGUF 原生块布局与解码公式（CPU/GPU 共用的唯一一份定义，保证逐位一致）。
// 布局与 ggml/GGUF 一致（无 ggml 代码引用，公式照规范重写）：
//   Q8_0: 34B   / 32 值  (fp16 d, 32×int8)
//   Q4_0: 18B   / 32 值  (fp16 d, 16B nibble: qs[j] 低半=元素j, 高半=元素j+16)
//   Q4_K: 144B  / 256 值 (fp16 d, fp16 dmin, 12B scales, 128B qs)
//   Q5_K: 176B  / 256 值 (同 Q4_K + 32B qh)
//   Q6_K: 210B  / 256 值 (128B ql, 64B qh, 16×int8 scales, fp16 d)
//   Q8_1: 36B   / 32 值  (fp16 d, fp16 s, 32×int8)  —— 激活块，非权重格式
//   IQ4_NL: 18B / 32 值  (fp16 d, 16B nibble；码表 kvalues_iq4nl 取自 ggml-common.h @ 3cf03257，见 src/gguf/dequant.cpp)
// 所有浮点运算顺序显式锁定（mul/sub/add 分开），GPU 侧禁用 FMA 收缩，CPU 侧测试用
// -ffp-contract=off，因此 CPU 参考解码与 GPU 解码的输出逐位一致。
#pragma once

#include <cstdint>
#include <cstring>

#include "pt10/types.hpp"

#if defined(__CUDACC__)
#include <cuda_fp16.h>
#endif

#if defined(__CUDACC__)
#define PT10_HD __host__ __device__
#else
#define PT10_HD
#endif

#if defined(__CUDA_ARCH__)
#define PT10_FMUL(a, b) __fmul_rn((a), (b))
#define PT10_FADD(a, b) __fadd_rn((a), (b))
#define PT10_FSUB(a, b) __fsub_rn((a), (b))
#else
#define PT10_FMUL(a, b) ((a) * (b))
#define PT10_FADD(a, b) ((a) + (b))
#define PT10_FSUB(a, b) ((a) - (b))
#endif

namespace pt10::kernels {

#pragma pack(push, 1)
struct BlockQ8_0 {
  uint16_t d;
  int8_t qs[32];
};
struct BlockQ4_0 {
  uint16_t d;
  uint8_t qs[16];
};
struct BlockQ4_K {
  uint16_t d;
  uint16_t dmin;
  uint8_t scales[12];
  uint8_t qs[128];
};
struct BlockQ5_K {
  uint16_t d;
  uint16_t dmin;
  uint8_t scales[12];
  uint8_t qh[32];
  uint8_t qs[128];
};
struct BlockQ6_K {
  uint8_t ql[128];
  uint8_t qh[64];
  int8_t scales[16];
  uint16_t d;
};
struct BlockQ8_1 {
  uint16_t d;
  uint16_t s;
  int8_t qs[32];
};
struct BlockIQ4_NL {
  uint16_t d;
  uint8_t qs[16];
};
#pragma pack(pop)

static_assert(sizeof(BlockQ8_0) == 34, "Q8_0 block must be 34 bytes");
static_assert(sizeof(BlockQ4_0) == 18, "Q4_0 block must be 18 bytes");
static_assert(sizeof(BlockQ4_K) == 144, "Q4_K block must be 144 bytes");
static_assert(sizeof(BlockQ5_K) == 176, "Q5_K block must be 176 bytes");
static_assert(sizeof(BlockQ6_K) == 210, "Q6_K block must be 210 bytes");
static_assert(sizeof(BlockQ8_1) == 36, "Q8_1 block must be 36 bytes");
static_assert(sizeof(BlockIQ4_NL) == 18, "IQ4_NL block must be 18 bytes");

/// IEEE 754 binary16 -> binary32（位精确）。GPU 用硬件指令，CPU 用位运算。
PT10_HD inline float pt10_half_to_float(uint16_t h) {
#if defined(__CUDA_ARCH__)
  return __half2float(__ushort_as_half(h));
#else
  const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (h >> 10) & 0x1Fu;
  uint32_t mant = h & 0x3FFu;
  uint32_t f;
  if (exp == 0) {
    if (mant == 0) {
      f = sign;
    } else {
      exp = 113u;
      while ((mant & 0x400u) == 0) {
        mant <<= 1;
        --exp;
      }
      mant &= 0x3FFu;
      f = sign | (exp << 23) | (mant << 13);
    }
  } else if (exp == 31u) {
    f = sign | 0x7F800000u | (mant << 13);
  } else {
    f = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float out;
  std::memcpy(&out, &f, sizeof(out));
  return out;
#endif
}

/// IQ4_NL 非线性 4-bit 码表（ggml-common.h kvalues_iq4nl @ 3cf03257）。
/// 码表以 4 个 32-bit 立即数（每字 4 个 little-endian int8）寄存器合成，不做局部数组查表：
/// 原实现 `const signed char tab[16]` 动态下标会被 nvcc 落到 local memory（ptxas 报 16B
/// stack frame），gemv/mmvq/dequant_row 的 IQ4_NL 实例都受影响；寄存器合成后逐值相同、0 stack。
PT10_HD inline int iq4nl_value(int i) {
  const unsigned idx = (unsigned)i & 15u;
  // idx 0..3: -127,-104,-83,-65 | 4..7: -49,-35,-22,-10
  // idx 8..11: 1,13,25,38       | 12..15: 53,69,89,113
  const uint32_t w = idx < 8u ? (idx < 4u ? 0xBFAD9881u : 0xF6EADDCFu)
                              : (idx < 12u ? 0x26190D01u : 0x71594535u);
  return (int)(int8_t)(uint8_t)((w >> ((idx & 3u) * 8u)) & 0xFFu);
}

/// K-quant 的 6-bit scale/min 解包（与 ggml 的 get_scale_min_k4 同一规则）。
PT10_HD inline void q4k_scale_min(const uint8_t* q, int j, uint8_t& d, uint8_t& m) {
  if (j < 4) {
    d = (uint8_t)(q[j] & 63u);
    m = (uint8_t)(q[j + 4] & 63u);
  } else {
    d = (uint8_t)((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
    m = (uint8_t)((q[j + 4] >> 4) | ((q[j] >> 6) << 4));
  }
}

// ---------------------------------------------------------------------------
// 单块解码：把一块 GGUF 数据解码成 floats（BE 个）。
// ---------------------------------------------------------------------------
PT10_HD inline void dequant_q8_0(const BlockQ8_0* b, float* y) {
  const float d = pt10_half_to_float(b->d);
  for (int i = 0; i < 32; ++i) y[i] = PT10_FMUL(d, (float)b->qs[i]);
}

PT10_HD inline void dequant_q4_0(const BlockQ4_0* b, float* y) {
  const float d = pt10_half_to_float(b->d);
  for (int i = 0; i < 16; ++i) {
    const uint8_t q = b->qs[i];
    y[i] = PT10_FMUL(d, (float)((int)(q & 0x0Fu) - 8));
    y[i + 16] = PT10_FMUL(d, (float)((int)(q >> 4) - 8));
  }
}

PT10_HD inline void dequant_q4_k(const BlockQ4_K* b, float* y) {
  const float d = pt10_half_to_float(b->d);
  const float mn = pt10_half_to_float(b->dmin);
  const uint8_t* q = b->qs;
  float* out = y;
  int is = 0;
  for (int j = 0; j < 256; j += 64) {
    uint8_t sc, m;
    q4k_scale_min(b->scales, is + 0, sc, m);
    const float d1 = PT10_FMUL(d, (float)sc);
    const float m1 = PT10_FMUL(mn, (float)m);
    q4k_scale_min(b->scales, is + 1, sc, m);
    const float d2 = PT10_FMUL(d, (float)sc);
    const float m2 = PT10_FMUL(mn, (float)m);
    for (int l = 0; l < 32; ++l) {
      out[l] = PT10_FSUB(PT10_FMUL(d1, (float)(int)(q[l] & 0x0Fu)), m1);
    }
    for (int l = 0; l < 32; ++l) {
      out[l + 32] = PT10_FSUB(PT10_FMUL(d2, (float)(int)(q[l] >> 4)), m2);
    }
    q += 32;
    out += 64;
    is += 2;
  }
}

PT10_HD inline void dequant_q5_k(const BlockQ5_K* b, float* y) {
  const float d = pt10_half_to_float(b->d);
  const float mn = pt10_half_to_float(b->dmin);
  const uint8_t* ql = b->qs;
  const uint8_t* qh = b->qh;
  float* out = y;
  int is = 0;
  uint32_t u1 = 1u, u2 = 2u;
  for (int j = 0; j < 256; j += 64) {
    uint8_t sc, m;
    q4k_scale_min(b->scales, is + 0, sc, m);
    const float d1 = PT10_FMUL(d, (float)sc);
    const float m1 = PT10_FMUL(mn, (float)m);
    q4k_scale_min(b->scales, is + 1, sc, m);
    const float d2 = PT10_FMUL(d, (float)sc);
    const float m2 = PT10_FMUL(mn, (float)m);
    for (int l = 0; l < 32; ++l) {
      const int v = (int)(ql[l] & 0x0Fu) + ((qh[l] & u1) ? 16 : 0);
      out[l] = PT10_FSUB(PT10_FMUL(d1, (float)v), m1);
    }
    for (int l = 0; l < 32; ++l) {
      const int v = (int)(ql[l] >> 4) + ((qh[l] & u2) ? 16 : 0);
      out[l + 32] = PT10_FSUB(PT10_FMUL(d2, (float)v), m2);
    }
    ql += 32;
    out += 64;
    is += 2;
    u1 <<= 2;
    u2 <<= 2;
  }
}

PT10_HD inline void dequant_q6_k(const BlockQ6_K* b, float* y) {
  const float d = pt10_half_to_float(b->d);
  const uint8_t* ql = b->ql;
  const uint8_t* qh = b->qh;
  const int8_t* sc = b->scales;
  float* out = y;
  for (int n = 0; n < 256; n += 128) {
    float* o = out;
    for (int l = 0; l < 32; ++l) {
      const int is = l / 16;
      const int q1 = (int)((ql[l + 0] & 0x0Fu) | (((qh[l] >> 0) & 3u) << 4)) - 32;
      const int q2 = (int)((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
      const int q3 = (int)((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
      const int q4 = (int)((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
      o[l + 0] = PT10_FMUL(PT10_FMUL(d, (float)sc[is + 0]), (float)q1);
      o[l + 32] = PT10_FMUL(PT10_FMUL(d, (float)sc[is + 2]), (float)q2);
      o[l + 64] = PT10_FMUL(PT10_FMUL(d, (float)sc[is + 4]), (float)q3);
      o[l + 96] = PT10_FMUL(PT10_FMUL(d, (float)sc[is + 6]), (float)q4);
    }
    out += 128;
    ql += 64;
    qh += 32;
    sc += 8;
  }
}

PT10_HD inline void dequant_iq4_nl(const BlockIQ4_NL* b, float* y) {
  const float d = pt10_half_to_float(b->d);
  for (int i = 0; i < 16; ++i) {
    const uint8_t q = b->qs[i];
    y[i] = PT10_FMUL(d, (float)iq4nl_value((int)(q & 0x0Fu)));
    y[i + 16] = PT10_FMUL(d, (float)iq4nl_value((int)(q >> 4)));
  }
}

/// 该 dtype 每块字节数 / 每块元素数（host 与 device 通用）。
PT10_HD inline std::size_t gguf_block_bytes(DType dt) {
  if (dt == DType::Q8_0) return 34;
  if (dt == DType::Q4_0) return 18;
  if (dt == DType::Q4_K) return 144;
  if (dt == DType::Q5_K) return 176;
  if (dt == DType::Q6_K) return 210;
  if (dt == DType::IQ4_NL) return 18;
  return 0;
}

PT10_HD inline long long gguf_block_elements(DType dt) {
  if (dt == DType::Q8_0 || dt == DType::Q4_0 || dt == DType::IQ4_NL) return 32;
  if (dt == DType::Q4_K || dt == DType::Q5_K || dt == DType::Q6_K) return 256;
  return 0;
}

/// 按 dtype 解码一块；不支持的 dtype 返回 false。
PT10_HD inline bool dequant_block(DType dt, const void* p, float* y) {
  if (dt == DType::Q8_0) {
    dequant_q8_0((const BlockQ8_0*)p, y);
    return true;
  } else if (dt == DType::Q4_0) {
    dequant_q4_0((const BlockQ4_0*)p, y);
    return true;
  } else if (dt == DType::Q4_K) {
    dequant_q4_k((const BlockQ4_K*)p, y);
    return true;
  } else if (dt == DType::Q5_K) {
    dequant_q5_k((const BlockQ5_K*)p, y);
    return true;
  } else if (dt == DType::Q6_K) {
    dequant_q6_k((const BlockQ6_K*)p, y);
    return true;
  } else if (dt == DType::IQ4_NL) {
    dequant_iq4_nl((const BlockIQ4_NL*)p, y);
    return true;
  }
  return false;
}

}  // namespace pt10::kernels
