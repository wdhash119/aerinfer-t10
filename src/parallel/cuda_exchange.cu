// SPDX-License-Identifier: Apache-2.0
// CUDA 数据面：1 行 peers 的 IPC pool、单边 peer-write allreduce（one-shot / push+reduce 两趟）、
// broadcast / allgather / barrier、以及 P2P 自检。owner: w-tp。
//
// 协议要点（v0，2-rank 实测 8 KiB 与 NInfer 4.83 µs 对照，见 tests/parallel）：
//   * 每个 rank 一块 device exchange pool（DeviceArena 首块，经 cudaIpcGetMemHandle 共享）。
//     pool = [PeerFlags 4096B][data region]。data region 按 parity = ar_seq&1 双缓冲：
//       每 parity 区大小 = 2*R*c 个 float（R = TP group 大小，c = 本层每份 chunk 元素数：
//       one-shot 时 c = n，push+reduce 时 c = align4(ceil(n/R))）。
//       - inbox slot[source i]   @ parity_base + i*c
//       - result slice[owner s]  @ parity_base + (R+s)*c   （push+reduce 第二趟）
//     双缓冲的作用：相邻两轮（e 与 e+1）写不同 parity；任一对端要写到 parity(e) 只能发生在
//     它完成第 e+1 轮全部 inbox 交换之后——而对端只有跑完第 e 轮 kernel 才会进入 e+1，
//     故不存在「e+1 覆盖 e 还在读的数据」的竞争（无需逐轮全局 lockstep，省 2 个跨卡往返）。
//   * 小消息（字节 <= 16 KiB）one-shot：每 rank 把 local 直接写进每个 peer 的 inbox[自己]，
//     置本 rank 计数到 target 后由最后一个 block 给 peers 置 inbox_ready[自己]=ar_seq；
//     等所有 peer 的 inbox_ready，再就地求和。
//   * 大消息 push+reduce 两趟：把 N 切成 R 份（owner = group 内序号 s），第一趟把各份 push 到
//     owner 的 inbox[自己]；owner 归约自己那份后第二趟把结果 push 回所有 peer 的 result[owner]；
//     各 rank 收齐 R 份后拷贝进 local。
//   * 跨 rank 加法顺序（M9-3/T-50）：one-shot 与 pushreduce（pass 2）及 HostStaging 全部
//     固定为 rank0..R-1 升序求和（自身贡献放在自己的 rank 位置，初值 0.0f），逐元素结果为
//     (((r0 + r1) + r2) + ...)，**不随集合实现/chunk/消息长度变化**；Auto 的 16 KiB 阈值只
//     选择实现（延迟），不改变数值。此前 one-shot 以 local 起头（各 rank 自身排第一）导致
//     跨实现/跨消息长度逐位不等，M9-3 统一为固定 rank 升序（见代码内 pass 4 注释）。
//   * 跨 rank 可见性：PTX .sys scope acquire/release + __threadfence_system()。
//   * broadcast/allgather 走 data region 起始处并仍带 push_done 逐轮 lockstep（非热路径）；
//     barrier 用独立的 barrier_ready 单调标志。
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "exchange_internal.hpp"
#include "pt10/device.hpp"
#include "pt10/parallel.hpp"
#include "pt10/types.hpp"

namespace pt10::parallel {
namespace detail {
namespace {

constexpr int kMaxBlocks = 8;
constexpr int kBlockThreads = 256;

struct alignas(128) PeerFlags {
  unsigned long long inbox_ready[kMaxRanks];               // [source group index] = ar_seq
  alignas(128) unsigned long long result_ready[kMaxRanks]; // [slice owner index] = ar_seq
  alignas(128) unsigned long long push_ready[kMaxRanks];   // [source index] = push_seq
  alignas(128) unsigned long long push_done[kMaxRanks];    // [global rank] = push_seq（push 轮次锁步）
  alignas(128) unsigned long long barrier_ready[kMaxRanks];// [global rank] = barrier_seq
  alignas(128) unsigned long long counters[4];  // 0=ar_inbox 1=ar_result 2=push 3=free
  // M15: 设备端单调序号与累计 block 计数，使集合通信 kernel 天然支持 CUDA Graph 多次回放。
  // 0=ar_seq, 1=inbox_base, 2=result_base, 3=push_seq, 4=push_base, 5=barrier_seq
  alignas(128) unsigned long long dev_seq[6];
};
static_assert(sizeof(PeerFlags) <= kFlagRegionBytes, "PeerFlags must fit the flag region");

// ---- PTX 系统域原子/顺序原语（sm_75 支持 .sys scope）----
__device__ __forceinline__ unsigned long long ptr_u64(const void* p) {
  return reinterpret_cast<unsigned long long>(p);
}
__device__ __forceinline__ unsigned long long ld_acquire_sys(const unsigned long long* p) {
  unsigned long long v;
  const unsigned long long a = ptr_u64(p);
  asm volatile("ld.acquire.sys.u64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ void st_release_sys(unsigned long long* p, unsigned long long v) {
  const unsigned long long a = ptr_u64(p);
  asm volatile("st.release.sys.u64 [%0], %1;" : : "l"(a), "l"(v) : "memory");
}
__device__ __forceinline__ unsigned long long ld_acquire_gpu(const unsigned long long* p) {
  unsigned long long v;
  const unsigned long long a = ptr_u64(p);
  asm volatile("ld.acquire.gpu.u64 %0, [%1];" : "=l"(v) : "l"(a) : "memory");
  return v;
}
__device__ __forceinline__ void poll_pause() { __nanosleep(64); }

struct PeerView {
  float* data;   // pool + kFlagRegionBytes
  PeerFlags* flags;
};

struct CommArgs {
  PeerView group[kMaxRanks];  // 按 group 内序号（tp_rank）索引
  PeerView all[kMaxRanks];    // 按 global rank 索引
  int group_size;
  int my_group_index;
  int n_ranks;
  int my_rank;
  unsigned long long ar_seq;        // allreduce 标志值
  unsigned long long inbox_target;  // counters[0] 目标（累计 block 数）
  unsigned long long result_target; // counters[1] 目标
  unsigned long long push_seq;      // push 标志值与 push_done 轮次
  unsigned long long push_target;   // counters[2] 目标
  unsigned long long barrier_seq;   // barrier 标志值
  int n;
  int chunk;
  float* local;
  float* out;
};

// push（broadcast/allgather）轮次锁步：等所有 rank 上一轮 push 完成，结尾回报本轮完成。
__device__ __forceinline__ void push_lockstep_begin(const CommArgs& a,
                                                    unsigned long long push_seq) {
  if (threadIdx.x == 0) {
    const PeerFlags* self = a.all[a.my_rank].flags;
    const unsigned long long want = push_seq - 1;
    for (int j = 0; j < a.n_ranks; ++j) {
      if (j == a.my_rank) continue;
      while (ld_acquire_sys(&self->push_done[j]) < want) poll_pause();
    }
  }
  __syncthreads();
}

__device__ __forceinline__ void push_lockstep_end(const CommArgs& a,
                                                  unsigned long long push_seq) {
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int j = 0; j < a.n_ranks; ++j) {
      if (j == a.my_rank) continue;
      st_release_sys(&a.all[j].flags->push_done[a.my_rank], push_seq);
    }
  }
}

// 本 block 到达后：最后一个 block 给 peers 置 signal 标志，然后所有 block 等本地计数到 target。
// kind: 0 = inbox_ready, 1 = result_ready（都按 group 内序号索引）。
__device__ __forceinline__ void block_complete(unsigned long long* counter, unsigned long long target,
                                               unsigned long long flag_value, const CommArgs& a,
                                               int kind) {
  if (threadIdx.x == 0) {
    const unsigned long long done = atomicAdd(counter, 1ULL) + 1ULL;
    if (done == target) {
      for (int p = 0; p < a.group_size; ++p) {
        if (p == a.my_group_index) continue;
        PeerFlags* pf = a.group[p].flags;
        if (kind == 0) {
          st_release_sys(&pf->inbox_ready[a.my_group_index], flag_value);
        } else {
          st_release_sys(&pf->result_ready[a.my_group_index], flag_value);
        }
      }
    }
    while (ld_acquire_gpu(counter) < target) poll_pause();
  }
  __syncthreads();
}

// ---- 16B 向量化拷贝（M13-TP4X）----
// 只做「逐元素复制」：不改变任何算术/归约顺序，故结果与标量版逐位一致。
// 要求 n%4==0 且首地址 16B 对齐，否则退回标量循环（覆盖任意几何/尾巴）。
__device__ __forceinline__ bool aligned16(const void* p) {
  return (reinterpret_cast<unsigned long long>(p) & 15ULL) == 0ULL;
}
__device__ __forceinline__ void copy_floats(float* dst, const float* src, int n, int tid,
                                            int stride) {
  if ((n & 3) == 0 && aligned16(dst) && aligned16(src)) {
    float4* d4 = reinterpret_cast<float4*>(dst);
    const float4* s4 = reinterpret_cast<const float4*>(src);
    const int n4 = n >> 2;
    for (int q = tid; q < n4; q += stride) d4[q] = s4[q];
  } else {
    for (int i = tid; i < n; i += stride) dst[i] = src[i];
  }
}

// ---------------- one-shot allreduce ----------------
__global__ void oneshot_kernel(CommArgs a) {
  const int R = a.group_size;
  const int me = a.my_group_index;
  const int n = a.n;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  PeerFlags* self_flags = a.group[me].flags;
  __shared__ unsigned long long s_ar_seq;
  __shared__ unsigned long long s_inbox_target;
  if (threadIdx.x == 0) {
    s_ar_seq = ld_acquire_gpu(&self_flags->dev_seq[0]) + 1ULL;
    s_inbox_target =
        ld_acquire_gpu(&self_flags->dev_seq[1]) + static_cast<unsigned long long>(gridDim.x);
  }
  __syncthreads();
  const unsigned long long ar_seq = s_ar_seq;
  const unsigned long long inbox_target = s_inbox_target;
  const std::size_t parity = static_cast<std::size_t>(ar_seq & 1ULL);
  const std::size_t region = static_cast<std::size_t>(2 * R) * static_cast<std::size_t>(n);
  float* self_base = a.group[me].data + parity * region;

  // 1) push local 到每个 peer 的 inbox[me]（parity 区）；16B 向量化（逐元素拷贝）
  for (int p = 0; p < R; ++p) {
    if (p == me) continue;
    float* dst = a.group[p].data + parity * region + static_cast<std::size_t>(me) * n;
    copy_floats(dst, a.local, n, tid, stride);
  }
  __threadfence_system();
  __syncthreads();

  // 2) 本 rank 全部 block 写完 → 通知 peers inbox_ready[me] = ar_seq
  block_complete(&self_flags->counters[0], inbox_target, ar_seq, a, 0);
  // 所有 block 已过 grid 屏障（均已读取 dev_seq），安全推进设备端计数
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    self_flags->dev_seq[0] = ar_seq;
    self_flags->dev_seq[1] = inbox_target;
  }

  // 3) 等所有 peer 的贡献到达
  if (threadIdx.x == 0) {
    for (int p = 0; p < R; ++p) {
      if (p == me) continue;
      while (ld_acquire_sys(&self_flags->inbox_ready[p]) < ar_seq) poll_pause();
    }
  }
  __syncthreads();
  __threadfence_system();

  // 4) local = sum_p inbox[p]，固定 rank0..R-1 升序（自身在 p==me 位置；普通 fp32 加法，
  //    不用 fma）。与 pushreduce_kernel pass 2（s=0; for src=0..R-1）及 host_allreduce 完全
  //    同序：跨 rank 加法顺序与 one-shot/pushreduce/chunk/消息长度无关，保证逐位一致。
  //    16B 向量化版仍逐元素先置 0 再按 p 升序累加（四个 lane 相互独立），逐位同标量版。
  if ((n & 3) == 0 && aligned16(a.local) && aligned16(self_base)) {
    const int n4 = n >> 2;
    const float4* sb4 = reinterpret_cast<const float4*>(self_base);
    float4* l4 = reinterpret_cast<float4*>(a.local);
    for (int q = tid; q < n4; q += stride) {
      const float4 selfv = l4[q];
      float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
      for (int p = 0; p < R; ++p) {
        const float4 v = (p == me) ? selfv
                                   : sb4[static_cast<std::size_t>(p) * n4 + q];
        sx += v.x;
        sy += v.y;
        sz += v.z;
        sw += v.w;
      }
      float4 outv;
      outv.x = sx;
      outv.y = sy;
      outv.z = sz;
      outv.w = sw;
      l4[q] = outv;
    }
  } else {
    for (int i = tid; i < n; i += stride) {
      const float self_val = a.local[i];
      float s = 0.0f;
      for (int p = 0; p < R; ++p) {
        s += (p == me) ? self_val : self_base[static_cast<std::size_t>(p) * n + i];
      }
      a.local[i] = s;
    }
  }
}

// ---------------- push + reduce 两趟 ----------------
__global__ void pushreduce_kernel(CommArgs a) {
  const int R = a.group_size;
  const int me = a.my_group_index;
  const int n = a.n;
  const int c = a.chunk;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  PeerFlags* self_flags = a.group[me].flags;
  __shared__ unsigned long long s_ar_seq;
  __shared__ unsigned long long s_inbox_target;
  __shared__ unsigned long long s_result_target;
  if (threadIdx.x == 0) {
    s_ar_seq = ld_acquire_gpu(&self_flags->dev_seq[0]) + 1ULL;
    s_inbox_target =
        ld_acquire_gpu(&self_flags->dev_seq[1]) + static_cast<unsigned long long>(gridDim.x);
    s_result_target =
        ld_acquire_gpu(&self_flags->dev_seq[2]) + static_cast<unsigned long long>(gridDim.x);
  }
  __syncthreads();
  const unsigned long long ar_seq = s_ar_seq;
  const unsigned long long inbox_target = s_inbox_target;
  const unsigned long long result_target = s_result_target;
  const std::size_t region = static_cast<std::size_t>(2 * R) * static_cast<std::size_t>(c);
  const std::size_t pbase = static_cast<std::size_t>(ar_seq & 1ULL) * region;
  float* self_base = a.group[me].data + pbase;

  // pass 1：对每个 slice owner s，把 local 的 [s*c, min(n,(s+1)*c)) 写进 owner s 的 inbox[me]
  // （16B 向量化；c 恒为 4 的倍数 → 满片对齐走 float4，尾片 len 非 4 倍数走标量）
  for (int s = 0; s < R; ++s) {
    const int begin = s * c;
    const int len = begin < n ? ((n - begin) < c ? (n - begin) : c) : 0;
    if (len <= 0) continue;
    float* dst = a.group[s].data + pbase + static_cast<std::size_t>(me) * c;
    copy_floats(dst, a.local + begin, len, tid, stride);
  }
  __threadfence_system();
  __syncthreads();

  block_complete(&self_flags->counters[0], inbox_target, ar_seq, a, 0);

  // 等 peers 对"我的 slice"的贡献全部到达
  if (threadIdx.x == 0) {
    for (int p = 0; p < R; ++p) {
      if (p == me) continue;
      while (ld_acquire_sys(&self_flags->inbox_ready[p]) < ar_seq) poll_pause();
    }
  }
  __syncthreads();
  __threadfence_system();

  // pass 2：归约我的 slice（inbox[src]*c），写入自己的 result[me] 并 push 到所有 peer 的 result[me]
  // （逐元素仍 s=0; src=0..R-1 升序求和，逐位同标量版；c 为 4 倍数 → 16B 向量化）
  {
    const int begin = me * c;
    const int len = begin < n ? ((n - begin) < c ? (n - begin) : c) : 0;
    if (len > 0 && (len & 3) == 0 && aligned16(self_base)) {
      const int len4 = len >> 2;
      for (int q = tid; q < len4; q += stride) {
        float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
        for (int src = 0; src < R; ++src) {
          const float4 v = *reinterpret_cast<const float4*>(
              self_base + static_cast<std::size_t>(src) * c + static_cast<std::size_t>(q) * 4);
          sx += v.x;
          sy += v.y;
          sz += v.z;
          sw += v.w;
        }
        float4 sv;
        sv.x = sx;
        sv.y = sy;
        sv.z = sz;
        sv.w = sw;
        *reinterpret_cast<float4*>(self_base + static_cast<std::size_t>(R + me) * c +
                                   static_cast<std::size_t>(q) * 4) = sv;
        for (int p = 0; p < R; ++p) {
          if (p == me) continue;
          *reinterpret_cast<float4*>(a.group[p].data + pbase +
                                     static_cast<std::size_t>(R + me) * c +
                                     static_cast<std::size_t>(q) * 4) = sv;
        }
      }
    } else {
      for (int i = tid; i < len; i += stride) {
        float s = 0.0f;
        for (int src = 0; src < R; ++src) s += self_base[static_cast<std::size_t>(src) * c + i];
        self_base[static_cast<std::size_t>(R + me) * c + i] = s;
        for (int p = 0; p < R; ++p) {
          if (p == me) continue;
          a.group[p].data[pbase + static_cast<std::size_t>(R + me) * c + i] = s;
        }
      }
    }
  }
  __threadfence_system();
  __syncthreads();

  block_complete(&self_flags->counters[1], result_target, ar_seq, a, 1);
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    self_flags->dev_seq[0] = ar_seq;
    self_flags->dev_seq[1] = inbox_target;
    self_flags->dev_seq[2] = result_target;
  }

  // 等所有 slice owner 的归约结果到达
  if (threadIdx.x == 0) {
    for (int s = 0; s < R; ++s) {
      if (s == me) continue;
      while (ld_acquire_sys(&self_flags->result_ready[s]) < ar_seq) poll_pause();
    }
  }
  __syncthreads();
  __threadfence_system();

  // 从本地 result 区把完整结果拷贝到 local。M13-TP4X：按 slice 循环（去掉了每元素 i/c 整数
  // 除法；旧实现约 20-30 cycle/元素），结果逐位不变。
  for (int s = 0; s < R; ++s) {
    const int begin = s * c;
    const int len = begin < n ? ((n - begin) < c ? (n - begin) : c) : 0;
    if (len <= 0) continue;
    copy_floats(a.local + begin, self_base + static_cast<std::size_t>(R + s) * c, len, tid,
                stride);
  }
}

// ---------------- M19-2：Prefill 大消息 FP16 线缆压缩 push+reduce（FP32 累加）----------------
__device__ __forceinline__ uint2 pack_f4_to_h4(float4 v) {
  const __half2 h01 = __floats2half2_rn(v.x, v.y);
  const __half2 h23 = __floats2half2_rn(v.z, v.w);
  uint2 out;
  out.x = *reinterpret_cast<const unsigned int*>(&h01);
  out.y = *reinterpret_cast<const unsigned int*>(&h23);
  return out;
}

__device__ __forceinline__ float4 unpack_h4_to_f4(uint2 u) {
  const __half2 h01 = *reinterpret_cast<const __half2*>(&u.x);
  const __half2 h23 = *reinterpret_cast<const __half2*>(&u.y);
  const float2 f01 = __half22float2(h01);
  const float2 f23 = __half22float2(h23);
  return make_float4(f01.x, f01.y, f23.x, f23.y);
}

__device__ __forceinline__ uint4 pack_f8_to_h8(float4 a, float4 b) {
  const uint2 lo = pack_f4_to_h4(a);
  const uint2 hi = pack_f4_to_h4(b);
  return make_uint4(lo.x, lo.y, hi.x, hi.y);
}

__device__ __forceinline__ void block_complete_one(unsigned long long* counter,
                                                   unsigned long long target,
                                                   unsigned long long flag_value,
                                                   PeerFlags* dst_flags, int kind, int me) {
  if (threadIdx.x == 0) {
    const unsigned long long done = atomicAdd(counter, 1ULL) + 1ULL;
    if (done == target) {
      if (kind == 0) {
        st_release_sys(&dst_flags->inbox_ready[me], flag_value);
      } else {
        st_release_sys(&dst_flags->result_ready[me], flag_value);
      }
    }
    while (ld_acquire_gpu(counter) < target) poll_pause();
  }
  __syncthreads();
}

// M30：2 级层级（PIX 配对 + PHB 配对）FP16 AllReduce（专为 4 卡两两 PIX、跨对 PHB 拓扑优化）。
// 将跨 CPU 根桥 (PHB) 的通信量从 flat 4-rank pushreduce 的 4×B 减半至 2×B：
//   Stage 1 (PIX 开关内): me <-> sib=(me^1) 交换对方半区 [2c] -> inbox[0..2c)
//   Stage 2 (PHB 跨对):   me 累加 local+sib 得 pair_sum，直推给 opp=(me^2) -> inbox[2c..4c)
//   Stage 3 (PIX 开关内): me 累加 pair_sum+opp 得终值，直写 local 与 sib -> result[6c..8c)
// 不改 PeerFlags 布局、复用双缓冲 region=8c halfs；由 PT10_PREFILL_AR_HIER=1（默认开）控制。
// M36: 2 线程/Q8块（16 块/warp）uint4 16B 合并访存 Q8 层级 AllReduce。
// 每线程用 4× float4 (16 元素) 读写 local，仅 1 次 __shfl_xor_sync(1) 求 32 元素 amax，
// 16 个 int8 打包为单个 uint4（STG.E.128 / LDG.E.128 跨 PCIe 传输）。
__device__ __forceinline__ float max_f4(float4 v) {
  return fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
}

__device__ __forceinline__ uint32_t pack_q8x4(float4 v, float inv) {
  int q0 = __float2int_rn(v.x * inv);
  int q1 = __float2int_rn(v.y * inv);
  int q2 = __float2int_rn(v.z * inv);
  int q3 = __float2int_rn(v.w * inv);
  q0 = max(-127, min(127, q0));
  q1 = max(-127, min(127, q1));
  q2 = max(-127, min(127, q2));
  q3 = max(-127, min(127, q3));
  return (static_cast<uint32_t>(q0) & 0xFFu) | ((static_cast<uint32_t>(q1) & 0xFFu) << 8) |
         ((static_cast<uint32_t>(q2) & 0xFFu) << 16) | ((static_cast<uint32_t>(q3) & 0xFFu) << 24);
}

__device__ __forceinline__ float4 unpack_q8x4(uint32_t u, float sc) {
  const int8_t b0 = static_cast<int8_t>(u & 0xFFu);
  const int8_t b1 = static_cast<int8_t>((u >> 8) & 0xFFu);
  const int8_t b2 = static_cast<int8_t>((u >> 16) & 0xFFu);
  const int8_t b3 = static_cast<int8_t>((u >> 24) & 0xFFu);
  return make_float4(sc * static_cast<float>(b0), sc * static_cast<float>(b1),
                     sc * static_cast<float>(b2), sc * static_cast<float>(b3));
}

__device__ __forceinline__ uint4 pack_q8x16(float4 v0, float4 v1, float4 v2, float4 v3,
                                            float inv) {
  return make_uint4(pack_q8x4(v0, inv), pack_q8x4(v1, inv), pack_q8x4(v2, inv), pack_q8x4(v3, inv));
}

__global__ void pushreduce_q8_hier_kernel(CommArgs a) {
  const int me = a.my_group_index;
  const int sib = me ^ 1;
  const int opp = me ^ 2;
  const int my_half = me & 1;
  const int sib_half = sib & 1;
  const int c = a.chunk;
  const int half_elems = 2 * c;
  const int nblk = half_elems >> 5;  // 32 元素/块
  const int nu16 = half_elems >> 4;  // 16 元素/uint4（每块 2 个 uint4）
  const std::size_t qs_bytes = static_cast<std::size_t>(nblk) * 32u;
  const std::size_t sc_bytes = (static_cast<std::size_t>(nblk) * 2u + 15u) & ~std::size_t(15u);
  const std::size_t slot_bytes = qs_bytes + sc_bytes;

  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  const int sub = threadIdx.x & 1;
  PeerFlags* self_flags = a.group[me].flags;

  __shared__ unsigned long long s_ar_seq;
  __shared__ unsigned long long s_t1;
  __shared__ unsigned long long s_t2;
  __shared__ unsigned long long s_t3;
  if (threadIdx.x == 0) {
    const unsigned long long c0 = ld_acquire_gpu(&self_flags->dev_seq[1]);
    const unsigned long long c1 = ld_acquire_gpu(&self_flags->dev_seq[2]);
    const unsigned long long g = static_cast<unsigned long long>(gridDim.x);
    s_ar_seq = ld_acquire_gpu(&self_flags->dev_seq[0]) + 1ULL;
    s_t1 = c0 + g;
    s_t2 = c1 + g;
    s_t3 = c0 + 2ULL * g;
  }
  __syncthreads();
  const unsigned long long ar_seq = s_ar_seq;
  const unsigned long long t1 = s_t1;
  const unsigned long long t2 = s_t2;
  const unsigned long long t3 = s_t3;

  const std::size_t region = static_cast<std::size_t>(8) * static_cast<std::size_t>(c);
  const std::size_t pbase = static_cast<std::size_t>(ar_seq & 1ULL) * region;
  std::uint8_t* self_b = reinterpret_cast<std::uint8_t*>(a.group[me].data + pbase);
  std::uint8_t* sib_b = reinterpret_cast<std::uint8_t*>(a.group[sib].data + pbase);
  std::uint8_t* opp_b = reinterpret_cast<std::uint8_t*>(a.group[opp].data + pbase);

  // Stage 1 (PIX): local[sib_half] 4×float4 -> Q8 uint4 (STG.E.128) -> sib->slot[0]
  {
    const float4* src4 =
        reinterpret_cast<const float4*>(a.local + static_cast<std::size_t>(sib_half) * half_elems);
    uint4* dst_u4 = reinterpret_cast<uint4*>(sib_b);
    __half* dst_sc = reinterpret_cast<__half*>(sib_b + qs_bytes);
    for (int i = tid; i < nu16; i += stride) {
      const int f4i = i << 2;
      const float4 v0 = src4[f4i + 0];
      const float4 v1 = src4[f4i + 1];
      const float4 v2 = src4[f4i + 2];
      const float4 v3 = src4[f4i + 3];
      float amax = fmaxf(fmaxf(max_f4(v0), max_f4(v1)), fmaxf(max_f4(v2), max_f4(v3)));
      amax = fmaxf(amax, __shfl_xor_sync(__activemask(), amax, 1));
      const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      dst_u4[i] = pack_q8x16(v0, v1, v2, v3, inv);
      if (sub == 0) dst_sc[i >> 1] = __float2half_rn(amax * (1.0f / 127.0f));
    }
  }
  __threadfence_system();
  __syncthreads();

  block_complete_one(&self_flags->counters[0], t1, ar_seq, a.group[sib].flags, 0, me);
  if (threadIdx.x == 0) {
    while (ld_acquire_sys(&self_flags->inbox_ready[sib]) < ar_seq) poll_pause();
  }
  __syncthreads();

  // Stage 2 (PHB): local[my_half] + self->slot[0] -> Q8 uint4 -> self->slot[2] & opp->slot[1]
  {
    const float4* src4 =
        reinterpret_cast<const float4*>(a.local + static_cast<std::size_t>(my_half) * half_elems);
    const uint4* in_u4 = reinterpret_cast<const uint4*>(self_b);
    const __half* in_sc = reinterpret_cast<const __half*>(self_b + qs_bytes);
    uint4* loc_u4 = reinterpret_cast<uint4*>(self_b + 2 * slot_bytes);
    __half* loc_sc = reinterpret_cast<__half*>(self_b + 2 * slot_bytes + qs_bytes);
    uint4* opp_u4 = reinterpret_cast<uint4*>(opp_b + slot_bytes);
    __half* opp_sc = reinterpret_cast<__half*>(opp_b + slot_bytes + qs_bytes);
    for (int i = tid; i < nu16; i += stride) {
      const int b = i >> 1;
      const int f4i = i << 2;
      const float sc = __half2float(in_sc[b]);
      const uint4 pk_in = in_u4[i];
      const float4 a0 = src4[f4i + 0], b0 = unpack_q8x4(pk_in.x, sc);
      const float4 a1 = src4[f4i + 1], b1 = unpack_q8x4(pk_in.y, sc);
      const float4 a2 = src4[f4i + 2], b2 = unpack_q8x4(pk_in.z, sc);
      const float4 a3 = src4[f4i + 3], b3 = unpack_q8x4(pk_in.w, sc);
      const float4 s0 = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
      const float4 s1 = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);
      const float4 s2 = make_float4(a2.x + b2.x, a2.y + b2.y, a2.z + b2.z, a2.w + b2.w);
      const float4 s3 = make_float4(a3.x + b3.x, a3.y + b3.y, a3.z + b3.z, a3.w + b3.w);
      float amax = fmaxf(fmaxf(max_f4(s0), max_f4(s1)), fmaxf(max_f4(s2), max_f4(s3)));
      amax = fmaxf(amax, __shfl_xor_sync(__activemask(), amax, 1));
      const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      const uint4 pk = pack_q8x16(s0, s1, s2, s3, inv);
      loc_u4[i] = pk;
      opp_u4[i] = pk;
      if (sub == 0) {
        const __half sc_h = __float2half_rn(amax * (1.0f / 127.0f));
        loc_sc[b] = sc_h;
        opp_sc[b] = sc_h;
      }
    }
  }
  __threadfence_system();
  __syncthreads();

  block_complete_one(&self_flags->counters[1], t2, ar_seq, a.group[opp].flags, 0, me);
  if (threadIdx.x == 0) {
    while (ld_acquire_sys(&self_flags->inbox_ready[opp]) < ar_seq) poll_pause();
  }
  __syncthreads();

  // Stage 3 (PIX): self->slot[2] + self->slot[1] -> Q8 uint4 -> sib->slot[3]
  // M40: 先发 sib_u4 + fence + notify sib（移出本地 dst4 写出延迟），
  // 再在等待 sib result_ready 期间从 L2 写出 local[my_half]（重叠通信与本地写）。
  {
    const uint4* p_u4 = reinterpret_cast<const uint4*>(self_b + 2 * slot_bytes);
    const __half* p_sc = reinterpret_cast<const __half*>(self_b + 2 * slot_bytes + qs_bytes);
    const uint4* o_u4 = reinterpret_cast<const uint4*>(self_b + slot_bytes);
    const __half* o_sc = reinterpret_cast<const __half*>(self_b + slot_bytes + qs_bytes);
    uint4* sib_u4 = reinterpret_cast<uint4*>(sib_b + 3 * slot_bytes);
    __half* sib_sc = reinterpret_cast<__half*>(sib_b + 3 * slot_bytes + qs_bytes);
    for (int i = tid; i < nu16; i += stride) {
      const int b = i >> 1;
      const float scp = __half2float(p_sc[b]);
      const float sco = __half2float(o_sc[b]);
      const uint4 pkp = p_u4[i];
      const uint4 pko = o_u4[i];
      const float4 a0 = unpack_q8x4(pkp.x, scp), b0 = unpack_q8x4(pko.x, sco);
      const float4 a1 = unpack_q8x4(pkp.y, scp), b1 = unpack_q8x4(pko.y, sco);
      const float4 a2 = unpack_q8x4(pkp.z, scp), b2 = unpack_q8x4(pko.z, sco);
      const float4 a3 = unpack_q8x4(pkp.w, scp), b3 = unpack_q8x4(pko.w, sco);
      const float4 s0 = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
      const float4 s1 = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);
      const float4 s2 = make_float4(a2.x + b2.x, a2.y + b2.y, a2.z + b2.z, a2.w + b2.w);
      const float4 s3 = make_float4(a3.x + b3.x, a3.y + b3.y, a3.z + b3.z, a3.w + b3.w);
      float amax = fmaxf(fmaxf(max_f4(s0), max_f4(s1)), fmaxf(max_f4(s2), max_f4(s3)));
      amax = fmaxf(amax, __shfl_xor_sync(__activemask(), amax, 1));
      const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
      const uint4 pk = pack_q8x16(s0, s1, s2, s3, inv);
      sib_u4[i] = pk;
      if (sub == 0) sib_sc[b] = __float2half_rn(amax * (1.0f / 127.0f));
    }
  }
  __threadfence_system();
  __syncthreads();

  block_complete_one(&self_flags->counters[0], t3, ar_seq, a.group[sib].flags, 1, me);
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    self_flags->dev_seq[0] = ar_seq;
    self_flags->dev_seq[1] = t3;
    self_flags->dev_seq[2] = t2;
  }
  // M40: 与 sib 的 PCIe result_ready 同步重叠，将终值写回 local[my_half]
  {
    float4* dst4 =
        reinterpret_cast<float4*>(a.local + static_cast<std::size_t>(my_half) * half_elems);
    const uint4* p_u4 = reinterpret_cast<const uint4*>(self_b + 2 * slot_bytes);
    const __half* p_sc = reinterpret_cast<const __half*>(self_b + 2 * slot_bytes + qs_bytes);
    const uint4* o_u4 = reinterpret_cast<const uint4*>(self_b + slot_bytes);
    const __half* o_sc = reinterpret_cast<const __half*>(self_b + slot_bytes + qs_bytes);
    for (int i = tid; i < nu16; i += stride) {
      const int b = i >> 1;
      const int f4i = i << 2;
      const float scp = __half2float(p_sc[b]);
      const float sco = __half2float(o_sc[b]);
      const uint4 pkp = p_u4[i];
      const uint4 pko = o_u4[i];
      const float4 a0 = unpack_q8x4(pkp.x, scp), b0 = unpack_q8x4(pko.x, sco);
      const float4 a1 = unpack_q8x4(pkp.y, scp), b1 = unpack_q8x4(pko.y, sco);
      const float4 a2 = unpack_q8x4(pkp.z, scp), b2 = unpack_q8x4(pko.z, sco);
      const float4 a3 = unpack_q8x4(pkp.w, scp), b3 = unpack_q8x4(pko.w, sco);
      dst4[f4i + 0] = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
      dst4[f4i + 1] = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);
      dst4[f4i + 2] = make_float4(a2.x + b2.x, a2.y + b2.y, a2.z + b2.z, a2.w + b2.w);
      dst4[f4i + 3] = make_float4(a3.x + b3.x, a3.y + b3.y, a3.z + b3.z, a3.w + b3.w);
    }
  }
  if (threadIdx.x == 0) {
    while (ld_acquire_sys(&self_flags->result_ready[sib]) < ar_seq) poll_pause();
  }
  __syncthreads();

  // 解包 sib 终值 slot[3] -> local[sib_half]（LDG.E.128 uint4 读）
  {
    float4* dst4 =
        reinterpret_cast<float4*>(a.local + static_cast<std::size_t>(sib_half) * half_elems);
    const uint4* in_u4 = reinterpret_cast<const uint4*>(self_b + 3 * slot_bytes);
    const __half* in_sc = reinterpret_cast<const __half*>(self_b + 3 * slot_bytes + qs_bytes);
    for (int i = tid; i < nu16; i += stride) {
      const int f4i = i << 2;
      const float sc = __half2float(in_sc[i >> 1]);
      const uint4 pk = in_u4[i];
      dst4[f4i + 0] = unpack_q8x4(pk.x, sc);
      dst4[f4i + 1] = unpack_q8x4(pk.y, sc);
      dst4[f4i + 2] = unpack_q8x4(pk.z, sc);
      dst4[f4i + 3] = unpack_q8x4(pk.w, sc);
    }
  }
}

__global__ void pushreduce_f16_hier_kernel(CommArgs a) {
  const int me = a.my_group_index;
  const int sib = me ^ 1;
  const int opp = me ^ 2;
  const int my_half = me & 1;
  const int sib_half = sib & 1;
  const int c = a.chunk;
  const int half_elems = 2 * c;
  const int half8 = half_elems >> 3;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  PeerFlags* self_flags = a.group[me].flags;

  __shared__ unsigned long long s_ar_seq;
  __shared__ unsigned long long s_t1;
  __shared__ unsigned long long s_t2;
  __shared__ unsigned long long s_t3;
  if (threadIdx.x == 0) {
    const unsigned long long c0 = ld_acquire_gpu(&self_flags->dev_seq[1]);
    const unsigned long long c1 = ld_acquire_gpu(&self_flags->dev_seq[2]);
    const unsigned long long g = static_cast<unsigned long long>(gridDim.x);
    s_ar_seq = ld_acquire_gpu(&self_flags->dev_seq[0]) + 1ULL;
    s_t1 = c0 + g;
    s_t2 = c1 + g;
    s_t3 = c0 + 2ULL * g;
  }
  __syncthreads();
  const unsigned long long ar_seq = s_ar_seq;
  const unsigned long long t1 = s_t1;
  const unsigned long long t2 = s_t2;
  const unsigned long long t3 = s_t3;

  const std::size_t region = static_cast<std::size_t>(8) * static_cast<std::size_t>(c);
  const std::size_t pbase = static_cast<std::size_t>(ar_seq & 1ULL) * region;
  __half* self_h = reinterpret_cast<__half*>(a.group[me].data + pbase);
  __half* sib_h = reinterpret_cast<__half*>(a.group[sib].data + pbase);
  __half* opp_h = reinterpret_cast<__half*>(a.group[opp].data + pbase);

  // Stage 1 (PIX): 推送 sib 负责的半区到 sib->slot[0..2c)
  {
    const float4* src4 =
        reinterpret_cast<const float4*>(a.local + static_cast<std::size_t>(sib_half) * half_elems);
    uint4* dst8 = reinterpret_cast<uint4*>(sib_h);
    for (int q = tid; q < half8; q += stride) {
      dst8[q] = pack_f8_to_h8(src4[2 * q], src4[2 * q + 1]);
    }
  }
  __threadfence_system();
  __syncthreads();

  block_complete_one(&self_flags->counters[0], t1, ar_seq, a.group[sib].flags, 0, me);
  if (threadIdx.x == 0) {
    while (ld_acquire_sys(&self_flags->inbox_ready[sib]) < ar_seq) poll_pause();
  }
  __syncthreads();

  // Stage 2 (PHB): local[my_half] + self[0..2c) -> FP16 -> 本地 self[4c..6c) & 直推 opp[2c..4c)
  {
    const float4* local4 =
        reinterpret_cast<const float4*>(a.local + static_cast<std::size_t>(my_half) * half_elems);
    const uint4* in_sib8 = reinterpret_cast<const uint4*>(self_h);
    uint4* pair_sum8 = reinterpret_cast<uint4*>(self_h + 2 * half_elems);
    uint4* dst_opp8 = reinterpret_cast<uint4*>(opp_h + half_elems);
    for (int q = tid; q < half8; q += stride) {
      const uint4 u_me = pack_f8_to_h8(local4[2 * q], local4[2 * q + 1]);
      const uint4 u_sib = in_sib8[q];
      const float4 a0 = unpack_h4_to_f4(make_uint2(u_me.x, u_me.y));
      const float4 a1 = unpack_h4_to_f4(make_uint2(u_me.z, u_me.w));
      const float4 b0 = unpack_h4_to_f4(make_uint2(u_sib.x, u_sib.y));
      const float4 b1 = unpack_h4_to_f4(make_uint2(u_sib.z, u_sib.w));
      const uint2 h0 =
          pack_f4_to_h4(make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w));
      const uint2 h1 =
          pack_f4_to_h4(make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w));
      const uint4 h8 = make_uint4(h0.x, h0.y, h1.x, h1.y);
      pair_sum8[q] = h8;
      dst_opp8[q] = h8;
    }
  }
  __threadfence_system();
  __syncthreads();

  block_complete_one(&self_flags->counters[1], t2, ar_seq, a.group[opp].flags, 0, me);
  if (threadIdx.x == 0) {
    while (ld_acquire_sys(&self_flags->inbox_ready[opp]) < ar_seq) poll_pause();
  }
  __syncthreads();

  // Stage 3 (PIX): pair_sum + opp[2c..4c) -> FP16 -> 直写 local[my_half] & 直推 sib[6c..8c)
  {
    float4* local4 =
        reinterpret_cast<float4*>(a.local + static_cast<std::size_t>(my_half) * half_elems);
    const uint4* pair_sum8 = reinterpret_cast<const uint4*>(self_h + 2 * half_elems);
    const uint4* in_opp8 = reinterpret_cast<const uint4*>(self_h + half_elems);
    uint4* dst_sib8 = reinterpret_cast<uint4*>(sib_h + 3 * half_elems);
    for (int q = tid; q < half8; q += stride) {
      const uint4 u_p = pair_sum8[q];
      const uint4 u_o = in_opp8[q];
      const float4 a0 = unpack_h4_to_f4(make_uint2(u_p.x, u_p.y));
      const float4 a1 = unpack_h4_to_f4(make_uint2(u_p.z, u_p.w));
      const float4 b0 = unpack_h4_to_f4(make_uint2(u_o.x, u_o.y));
      const float4 b1 = unpack_h4_to_f4(make_uint2(u_o.z, u_o.w));
      const uint2 h0 =
          pack_f4_to_h4(make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w));
      const uint2 h1 =
          pack_f4_to_h4(make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w));
      local4[2 * q] = unpack_h4_to_f4(h0);
      local4[2 * q + 1] = unpack_h4_to_f4(h1);
      dst_sib8[q] = make_uint4(h0.x, h0.y, h1.x, h1.y);
    }
  }
  __threadfence_system();
  __syncthreads();

  block_complete_one(&self_flags->counters[0], t3, ar_seq, a.group[sib].flags, 1, me);
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    self_flags->dev_seq[0] = ar_seq;
    self_flags->dev_seq[1] = t3;
    self_flags->dev_seq[2] = t2;
  }
  if (threadIdx.x == 0) {
    while (ld_acquire_sys(&self_flags->result_ready[sib]) < ar_seq) poll_pause();
  }
  __syncthreads();

  // 解包 sib 的终值 [6c..8c) -> local[sib_half]（uint4 16B 合并读）
  {
    float4* dst4 =
        reinterpret_cast<float4*>(a.local + static_cast<std::size_t>(sib_half) * half_elems);
    const uint4* src8 = reinterpret_cast<const uint4*>(self_h + 3 * half_elems);
    for (int q = tid; q < half8; q += stride) {
      const uint4 u = src8[q];
      dst4[2 * q] = unpack_h4_to_f4(make_uint2(u.x, u.y));
      dst4[2 * q + 1] = unpack_h4_to_f4(make_uint2(u.z, u.w));
    }
  }
}

__global__ void pushreduce_f16_kernel(CommArgs a) {
  const int R = a.group_size;
  const int me = a.my_group_index;
  const int n = a.n;
  const int c = a.chunk;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  PeerFlags* self_flags = a.group[me].flags;
  __shared__ unsigned long long s_ar_seq;
  __shared__ unsigned long long s_inbox_target;
  __shared__ unsigned long long s_result_target;
  if (threadIdx.x == 0) {
    s_ar_seq = ld_acquire_gpu(&self_flags->dev_seq[0]) + 1ULL;
    s_inbox_target =
        ld_acquire_gpu(&self_flags->dev_seq[1]) + static_cast<unsigned long long>(gridDim.x);
    s_result_target =
        ld_acquire_gpu(&self_flags->dev_seq[2]) + static_cast<unsigned long long>(gridDim.x);
  }
  __syncthreads();
  const unsigned long long ar_seq = s_ar_seq;
  const unsigned long long inbox_target = s_inbox_target;
  const unsigned long long result_target = s_result_target;
  const std::size_t region = static_cast<std::size_t>(2 * R) * static_cast<std::size_t>(c);
  const std::size_t pbase = static_cast<std::size_t>(ar_seq & 1ULL) * region;
  __half* self_h = reinterpret_cast<__half*>(a.group[me].data + pbase);

  // M21-1 pass 1：环形错峰 (me+step)%R 消除 4-to-1 PCIe incast；跳过 s==me（pass 2 直读本地）；
  // 对齐满足时用 16B(uint4=8 half) 合并写满 PCIe TLP。
  for (int step = 1; step < R; ++step) {
    const int s = (me + step) % R;
    const int begin = s * c;
    const int len = begin < n ? ((n - begin) < c ? (n - begin) : c) : 0;
    if (len <= 0) continue;
    const float4* src4 = reinterpret_cast<const float4*>(a.local + begin);
    __half* dst_h = reinterpret_cast<__half*>(a.group[s].data + pbase) +
                    static_cast<std::size_t>(me) * c;
    if (((c & 7) == 0) && ((len & 7) == 0)) {
      const int len8 = len >> 3;
      uint4* dst8 = reinterpret_cast<uint4*>(dst_h);
      for (int q = tid; q < len8; q += stride) {
        dst8[q] = pack_f8_to_h8(src4[2 * q], src4[2 * q + 1]);
      }
    } else {
      const int len4 = len >> 2;
      uint2* dst4 = reinterpret_cast<uint2*>(dst_h);
      for (int q = tid; q < len4; q += stride) {
        dst4[q] = pack_f4_to_h4(src4[q]);
      }
    }
  }
  __threadfence_system();
  __syncthreads();

  block_complete(&self_flags->counters[0], inbox_target, ar_seq, a, 0);

  if (threadIdx.x == 0) {
    for (int p = 0; p < R; ++p) {
      if (p == me) continue;
      while (ld_acquire_sys(&self_flags->inbox_ready[p]) < ar_seq) poll_pause();
    }
  }
  __syncthreads();
  __threadfence_system();

  // M21-1 pass 2a：FP32 升序归约本 rank 的 slice（src==me 直读 a.local 并按 FP16 舍入保持逐位一致），
  // 写入 a.local[me] 与本地 self_res[me]；pass 2b 再按环形错峰逐 peer 连续 16B(uint4) 流式推送。
  {
    const int begin = me * c;
    const int len = begin < n ? ((n - begin) < c ? (n - begin) : c) : 0;
    float4* local4 = reinterpret_cast<float4*>(a.local + begin);
    __half* self_res_h = self_h + static_cast<std::size_t>(R + me) * c;
    if (((c & 7) == 0) && ((len & 7) == 0)) {
      const int len8 = len >> 3;
      uint4* self_res8 = reinterpret_cast<uint4*>(self_res_h);
      for (int q = tid; q < len8; q += stride) {
        float sx0 = 0.0f, sy0 = 0.0f, sz0 = 0.0f, sw0 = 0.0f;
        float sx1 = 0.0f, sy1 = 0.0f, sz1 = 0.0f, sw1 = 0.0f;
        for (int src = 0; src < R; ++src) {
          uint4 u8;
          if (src == me) {
            u8 = pack_f8_to_h8(local4[2 * q], local4[2 * q + 1]);
          } else {
            u8 = reinterpret_cast<const uint4*>(
                self_h + static_cast<std::size_t>(src) * c)[q];
          }
          const float4 v0 = unpack_h4_to_f4(make_uint2(u8.x, u8.y));
          const float4 v1 = unpack_h4_to_f4(make_uint2(u8.z, u8.w));
          sx0 += v0.x; sy0 += v0.y; sz0 += v0.z; sw0 += v0.w;
          sx1 += v1.x; sy1 += v1.y; sz1 += v1.z; sw1 += v1.w;
        }
        const uint2 h0 = pack_f4_to_h4(make_float4(sx0, sy0, sz0, sw0));
        const uint2 h1 = pack_f4_to_h4(make_float4(sx1, sy1, sz1, sw1));
        local4[2 * q] = unpack_h4_to_f4(h0);
        local4[2 * q + 1] = unpack_h4_to_f4(h1);
        self_res8[q] = make_uint4(h0.x, h0.y, h1.x, h1.y);
      }
      for (int step = 1; step < R; ++step) {
        const int p = (me + step) % R;
        uint4* dst8 = reinterpret_cast<uint4*>(
            reinterpret_cast<__half*>(a.group[p].data + pbase) +
            static_cast<std::size_t>(R + me) * c);
        for (int q = tid; q < len8; q += stride) {
          dst8[q] = self_res8[q];
        }
      }
    } else {
      const int len4 = len >> 2;
      uint2* self_res4 = reinterpret_cast<uint2*>(self_res_h);
      for (int q = tid; q < len4; q += stride) {
        float sx = 0.0f, sy = 0.0f, sz = 0.0f, sw = 0.0f;
        for (int src = 0; src < R; ++src) {
          const uint2 u = (src == me)
                              ? pack_f4_to_h4(local4[q])
                              : reinterpret_cast<const uint2*>(
                                    self_h + static_cast<std::size_t>(src) * c)[q];
          const float4 v = unpack_h4_to_f4(u);
          sx += v.x;
          sy += v.y;
          sz += v.z;
          sw += v.w;
        }
        const float4 sv = make_float4(sx, sy, sz, sw);
        const uint2 h_sv = pack_f4_to_h4(sv);
        local4[q] = unpack_h4_to_f4(h_sv);
        self_res4[q] = h_sv;
      }
      for (int step = 1; step < R; ++step) {
        const int p = (me + step) % R;
        uint2* dst4 = reinterpret_cast<uint2*>(
            reinterpret_cast<__half*>(a.group[p].data + pbase) +
            static_cast<std::size_t>(R + me) * c);
        for (int q = tid; q < len4; q += stride) {
          dst4[q] = self_res4[q];
        }
      }
    }
  }
  __threadfence_system();
  __syncthreads();

  block_complete(&self_flags->counters[1], result_target, ar_seq, a, 1);
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    self_flags->dev_seq[0] = ar_seq;
    self_flags->dev_seq[1] = inbox_target;
    self_flags->dev_seq[2] = result_target;
  }

  if (threadIdx.x == 0) {
    for (int s = 0; s < R; ++s) {
      if (s == me) continue;
      while (ld_acquire_sys(&self_flags->result_ready[s]) < ar_seq) poll_pause();
    }
  }
  __syncthreads();
  __threadfence_system();

  // pass 3：仅解包其他 owner 的 result[s] 写回 a.local（me 分片已在 pass 2 直写）
  for (int s = 0; s < R; ++s) {
    if (s == me) continue;
    const int begin = s * c;
    const int len = begin < n ? ((n - begin) < c ? (n - begin) : c) : 0;
    if (len <= 0) continue;
    const int len4 = len >> 2;
    const uint2* src4 =
        reinterpret_cast<const uint2*>(self_h + static_cast<std::size_t>(R + s) * c);
    float4* dst4 = reinterpret_cast<float4*>(a.local + begin);
    for (int q = tid; q < len4; q += stride) {
      dst4[q] = unpack_h4_to_f4(src4[q]);
    }
  }
}

// ---------------- broadcast（全 rank）----------------
__global__ void broadcast_kernel(CommArgs a, int root) {
  const int n = a.n;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  PeerFlags* self_flags = a.all[a.my_rank].flags;
  __shared__ unsigned long long s_push_seq;
  __shared__ unsigned long long s_push_target;
  if (threadIdx.x == 0) {
    s_push_seq = ld_acquire_gpu(&self_flags->dev_seq[3]) + 1ULL;
    s_push_target =
        ld_acquire_gpu(&self_flags->dev_seq[4]) + static_cast<unsigned long long>(gridDim.x);
  }
  __syncthreads();
  const unsigned long long push_seq = s_push_seq;
  const unsigned long long push_target = s_push_target;

  push_lockstep_begin(a, push_seq);

  if (a.my_rank == root) {
    for (int j = 0; j < a.n_ranks; ++j) {
      if (j == root) continue;
      float* dst = a.all[j].data;
      copy_floats(dst, a.local, n, tid, stride);  // M13-TP4X：16B 向量化逐元素拷贝
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
      const unsigned long long done = atomicAdd(&self_flags->counters[2], 1ULL) + 1ULL;
      if (done == push_target) {
        for (int j = 0; j < a.n_ranks; ++j) {
          if (j == root) continue;
          st_release_sys(&a.all[j].flags->push_ready[root], push_seq);
        }
      }
      while (ld_acquire_gpu(&self_flags->counters[2]) < push_target) poll_pause();
    }
    __syncthreads();
  } else {
    if (threadIdx.x == 0) {
      atomicAdd(&self_flags->counters[2], 1ULL);  // 保持 counters[2] 与 push 调用次数同步
      while (ld_acquire_gpu(&self_flags->counters[2]) < push_target) poll_pause();
      while (ld_acquire_sys(&self_flags->push_ready[root]) < push_seq) poll_pause();
    }
    __syncthreads();
    __threadfence_system();
    const float* src = a.all[a.my_rank].data;
    copy_floats(a.local, src, n, tid, stride);
  }
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    self_flags->dev_seq[3] = push_seq;
    self_flags->dev_seq[4] = push_target;
  }

  push_lockstep_end(a, push_seq);
}

// ---------------- allgather（TP group 内）----------------
__global__ void allgather_kernel(CommArgs a) {
  const int R = a.group_size;
  const int me = a.my_group_index;
  const int nl = a.n;
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  const int stride = gridDim.x * blockDim.x;
  PeerFlags* self_flags = a.group[me].flags;
  float* self_data = a.group[me].data;
  __shared__ unsigned long long s_push_seq;
  __shared__ unsigned long long s_push_target;
  if (threadIdx.x == 0) {
    s_push_seq = ld_acquire_gpu(&self_flags->dev_seq[3]) + 1ULL;
    s_push_target =
        ld_acquire_gpu(&self_flags->dev_seq[4]) + static_cast<unsigned long long>(gridDim.x);
  }
  __syncthreads();
  const unsigned long long push_seq = s_push_seq;
  const unsigned long long push_target = s_push_target;

  push_lockstep_begin(a, push_seq);

  for (int p = 0; p < R; ++p) {
    float* dst = a.group[p].data + static_cast<std::size_t>(me) * nl;
    copy_floats(dst, a.local, nl, tid, stride);  // M13-TP4X：16B 向量化逐元素拷贝
  }
  __threadfence_system();
  __syncthreads();
  if (threadIdx.x == 0) {
    const unsigned long long done = atomicAdd(&self_flags->counters[2], 1ULL) + 1ULL;
    if (done == push_target) {
      for (int p = 0; p < R; ++p) {
        if (p == me) continue;
        st_release_sys(&a.group[p].flags->push_ready[me], push_seq);
      }
    }
    while (ld_acquire_gpu(&self_flags->counters[2]) < push_target) poll_pause();
  }
  __syncthreads();
  if (blockIdx.x == 0 && threadIdx.x == 0) {
    self_flags->dev_seq[3] = push_seq;
    self_flags->dev_seq[4] = push_target;
  }

  if (threadIdx.x == 0) {
    for (int s = 0; s < R; ++s) {
      if (s == me) continue;
      while (ld_acquire_sys(&self_flags->push_ready[s]) < push_seq) poll_pause();
    }
  }
  __syncthreads();
  __threadfence_system();

  const int total = R * nl;
  copy_floats(a.out, self_data, total, tid, stride);  // M13-TP4X：16B 向量化逐元素拷贝

  push_lockstep_end(a, push_seq);
}

// ---------------- barrier ----------------
__global__ void barrier_kernel(CommArgs a) {
  if (threadIdx.x != 0) return;
  PeerFlags* self_flags = a.all[a.my_rank].flags;
  const unsigned long long barrier_seq = self_flags->dev_seq[5] + 1ULL;
  self_flags->dev_seq[5] = barrier_seq;
  // 先向 peers 宣告自己已到达（本 kernel 排在先前集合通信之后，故此刻先前工作已完成），
  // 再等所有 peer 的到达标志——顺序反了会在第一轮互等死锁。
  for (int j = 0; j < a.n_ranks; ++j) {
    if (j == a.my_rank) continue;
    st_release_sys(&a.all[j].flags->barrier_ready[a.my_rank], barrier_seq);
  }
  for (int j = 0; j < a.n_ranks; ++j) {
    if (j == a.my_rank) continue;
    while (ld_acquire_sys(&self_flags->barrier_ready[j]) < barrier_seq) poll_pause();
  }
}

void check_launch(const char* what) {
  const cudaError_t err = cudaGetLastError();
  if (err != cudaSuccess) {
    throw Error(Error::Code::Device, std::string("parallel kernel launch failed: ") + what,
                cudaGetErrorString(err));
  }
}

void check_cuda(cudaError_t err, const char* what) {
  if (err != cudaSuccess) {
    throw Error(Error::Code::Device, std::string("cuda: ") + what, cudaGetErrorString(err));
  }
}

// 进程内计数器累计（每个 runtime 的 pool 是新的，bootstrap 时由 cuda_reset_comm_state 归零）
unsigned long long g_inbox_total = 0;
unsigned long long g_result_total = 0;
unsigned long long g_push_total = 0;

int blocks_for(int n_floats) {
  const int bytes = n_floats * 4;
  int b = (bytes + 65535) / 65536;
  if (b < 1) b = 1;
  if (b > kMaxBlocks) b = kMaxBlocks;
  return b;
}

CommArgs make_args(const OpenedPeers& peers, int my_rank, int n_ranks, int tp, int tp_rank,
                   float* local, float* out, int n, int chunk) {
  CommArgs a{};
  a.n_ranks = n_ranks;
  a.my_rank = my_rank;
  a.group_size = tp;
  a.my_group_index = tp_rank;
  a.n = n;
  a.chunk = chunk;
  a.local = local;
  a.out = out;
  for (int j = 0; j < n_ranks && j < kMaxRanks; ++j) {
    char* base = static_cast<char*>(peers.pool[j]);
    a.all[j].flags = reinterpret_cast<PeerFlags*>(base);
    a.all[j].data = reinterpret_cast<float*>(base + kFlagRegionBytes);
  }
  const int stage_base = (my_rank / tp) * tp;
  for (int i = 0; i < tp && i < kMaxRanks; ++i) {
    const int g = stage_base + i;
    char* base = static_cast<char*>(peers.pool[g]);
    a.group[i].flags = reinterpret_cast<PeerFlags*>(base);
    a.group[i].data = reinterpret_cast<float*>(base + kFlagRegionBytes);
  }
  return a;
}

// ---- 计时 ----
bool g_timing_enabled = false;
bool g_events_ready = false;
cudaEvent_t g_ev_begin = nullptr;
cudaEvent_t g_ev_end = nullptr;
thread_local cudaStream_t g_comm_stream = nullptr;

void ensure_events() {
  if (g_events_ready) return;
  check_cuda(cudaEventCreate(&g_ev_begin), "cudaEventCreate(begin)");
  check_cuda(cudaEventCreate(&g_ev_end), "cudaEventCreate(end)");
  g_events_ready = true;
}

}  // namespace

void cuda_zero_pool_flags(void* pool_base) {
  if (pool_base == nullptr) return;
  check_cuda(cudaMemset(pool_base, 0, kFlagRegionBytes), "cudaMemset(pool flags)");
}

void cuda_reset_comm_state() {
  g_inbox_total = 0;
  g_result_total = 0;
  g_push_total = 0;
}

bool cuda_export_pool(void* pool_base, int device_id, bool want_ipc,
                      unsigned char blob[kRdzvBlobBytes]) {
  std::memset(blob, 0, kRdzvBlobBytes);
  std::uint32_t magic = kBlobMagic;
  std::int32_t dev = device_id;
  std::uint32_t ipc_ok = 0;
  std::memcpy(blob + 0, &magic, 4);
  std::memcpy(blob + 4, &dev, 4);
  if (want_ipc && pool_base != nullptr) {
    check_cuda(cudaSetDevice(device_id), "cudaSetDevice");
    cudaIpcMemHandle_t h;
    std::memset(&h, 0, sizeof(h));
    const cudaError_t err = cudaIpcGetMemHandle(&h, pool_base);
    if (err == cudaSuccess) {
      static_assert(sizeof(cudaIpcMemHandle_t) <= 64, "IPC handle larger than blob slot");
      std::memcpy(blob + 16, &h, sizeof(h));
      ipc_ok = 1;
    } else {
      cudaGetLastError();  // 清掉错误，由上层决定降级
    }
  }
  std::memcpy(blob + 8, &ipc_ok, 4);
  return ipc_ok != 0;
}

OpenedPeers cuda_open_peers(int my_rank, int n_ranks, int my_device, void* my_pool_base,
                            const unsigned char* blobs) {
  OpenedPeers out;
  out.pool[my_rank] = my_pool_base;
  bool all_ok = true;
  for (int j = 0; j < n_ranks; ++j) {
    if (j == my_rank) continue;
    const unsigned char* b = blobs + static_cast<std::size_t>(j) * kRdzvBlobBytes;
    std::uint32_t magic = 0, ipc_ok = 0;
    std::int32_t dev = -1;
    std::memcpy(&magic, b + 0, 4);
    std::memcpy(&dev, b + 4, 4);
    std::memcpy(&ipc_ok, b + 8, 4);
    if (magic != kBlobMagic || ipc_ok == 0) {
      all_ok = false;
      continue;
    }
    cudaIpcMemHandle_t h;
    std::memcpy(&h, b + 16, sizeof(h));
    void* ptr = nullptr;
    check_cuda(cudaSetDevice(my_device), "cudaSetDevice");
    const cudaError_t err = cudaIpcOpenMemHandle(&ptr, h, cudaIpcMemLazyEnablePeerAccess);
    if (err != cudaSuccess) {
      cudaGetLastError();
      all_ok = false;
      continue;
    }
    out.pool[j] = ptr;
    out.opened_mask |= (1u << j);
  }
  out.p2p_ok = all_ok;
  if (!all_ok) {
    cuda_close_peers(out, my_rank, n_ranks);
    out.pool[my_rank] = my_pool_base;
  }
  return out;
}

void cuda_close_peers(OpenedPeers& peers, int my_rank, int n_ranks) {
  for (int j = 0; j < n_ranks; ++j) {
    if (j == my_rank) continue;
    if ((peers.opened_mask & (1u << j)) && peers.pool[j] != nullptr) {
      cudaIpcCloseMemHandle(peers.pool[j]);
      peers.pool[j] = nullptr;
    }
  }
  peers.opened_mask = 0;
  peers.p2p_ok = false;
}

bool cuda_device_can_access_peer(int device, int peer_device) {
  int ok = 0;
  if (cudaDeviceCanAccessPeer(&ok, device, peer_device) != cudaSuccess) {
    cudaGetLastError();
    return false;
  }
  return ok != 0;
}

void cuda_copy_d2h(const void* dev, void* host, std::size_t bytes) {
  check_cuda(cudaMemcpy(host, dev, bytes, cudaMemcpyDeviceToHost), "copy D2H");
}

void cuda_copy_h2d(void* dev, const void* host, std::size_t bytes) {
  check_cuda(cudaMemcpy(dev, host, bytes, cudaMemcpyHostToDevice), "copy H2D");
}

void cuda_copy_d2d(const void* src, void* dst, std::size_t bytes) {
  check_cuda(cudaMemcpy(dst, src, bytes, cudaMemcpyDeviceToDevice), "copy D2D");
}

void cuda_sync_device() { check_cuda(cudaDeviceSynchronize(), "cudaDeviceSynchronize"); }

void launch_oneshot(const OpenedPeers& peers, int my_rank, int n_ranks, int tp, int tp_rank,
                    std::uint64_t seq, std::uint64_t ar_seq, float* local, int n) {
  (void)seq;
  CommArgs a = make_args(peers, my_rank, n_ranks, tp, tp_rank, local, nullptr, n, n);
  const int blocks = blocks_for(n);
  a.ar_seq = ar_seq;
  g_inbox_total += static_cast<unsigned long long>(blocks);
  g_result_total += static_cast<unsigned long long>(blocks);
  a.inbox_target = g_inbox_total;
  a.result_target = g_result_total;
  oneshot_kernel<<<blocks, kBlockThreads, 0, g_comm_stream>>>(a);
  check_launch("oneshot_kernel");
}

void launch_pushreduce(const OpenedPeers& peers, int my_rank, int n_ranks, int tp, int tp_rank,
                       std::uint64_t seq, std::uint64_t ar_seq, float* local, int n, int chunk) {
  (void)seq;
  CommArgs a = make_args(peers, my_rank, n_ranks, tp, tp_rank, local, nullptr, n, chunk);
  const int blocks = blocks_for(n);
  a.ar_seq = ar_seq;
  g_inbox_total += static_cast<unsigned long long>(blocks);
  g_result_total += static_cast<unsigned long long>(blocks);
  a.inbox_target = g_inbox_total;
  a.result_target = g_result_total;
  const bool want_fp16 = []() {
    const char* v = std::getenv("PT10_PREFILL_AR_FP16");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
  }();
  const bool want_hier = []() {
    const char* v = std::getenv("PT10_PREFILL_AR_HIER");
    return v == nullptr || v[0] == '\0' || std::strcmp(v, "0") != 0;
  }();
  const bool want_q8 = []() {
    const char* v = std::getenv("PT10_PREFILL_AR_Q8");
    return v != nullptr && v[0] != '\0' && std::strcmp(v, "0") != 0;
  }();
  if (want_q8 && tp == 4 && n >= 65536 && (chunk * 4 == n) && (chunk & 15) == 0 &&
      (reinterpret_cast<std::uintptr_t>(local) & 15u) == 0u) {
    static const int kHierBlocks = []() {
      const char* v = std::getenv("PT10_PREFILL_AR_BLOCKS");
      if (v != nullptr && v[0] != '\0') {
        const int x = std::atoi(v);
        if (x >= 1 && x <= 32) return x;
      }
      return kMaxBlocks;
    }();
    const int hblocks = kHierBlocks;
    g_inbox_total += static_cast<unsigned long long>(2 * hblocks - blocks);
    g_result_total += static_cast<unsigned long long>(hblocks - blocks);
    a.inbox_target = g_inbox_total;
    a.result_target = g_result_total;
    pushreduce_q8_hier_kernel<<<hblocks, kBlockThreads, 0, g_comm_stream>>>(a);
    check_launch("pushreduce_q8_hier_kernel");
  } else if (want_fp16 && want_hier && tp == 4 && n >= 65536 && (chunk * 4 == n) && (chunk & 7) == 0 &&
      (reinterpret_cast<std::uintptr_t>(local) & 15u) == 0u) {
    static const int kHierBlocks = []() {
      const char* v = std::getenv("PT10_PREFILL_AR_BLOCKS");
      if (v != nullptr && v[0] != '\0') {
        const int x = std::atoi(v);
        if (x >= 1 && x <= 32) return x;
      }
      return kMaxBlocks;
    }();
    const int hblocks = kHierBlocks;
    // 重新按 hblocks 累计计数器（兼容 kMaxBlocks 默认值）
    g_inbox_total += static_cast<unsigned long long>(2 * hblocks - blocks);
    g_result_total += static_cast<unsigned long long>(hblocks - blocks);
    a.inbox_target = g_inbox_total;
    a.result_target = g_result_total;
    pushreduce_f16_hier_kernel<<<hblocks, kBlockThreads, 0, g_comm_stream>>>(a);
    check_launch("pushreduce_f16_hier_kernel");
  } else if (want_fp16 && n >= 65536 && (n & 3) == 0 && (chunk & 3) == 0 &&
             (reinterpret_cast<std::uintptr_t>(local) & 15u) == 0u) {
    pushreduce_f16_kernel<<<blocks, kBlockThreads, 0, g_comm_stream>>>(a);
    check_launch("pushreduce_f16_kernel");
  } else {
    pushreduce_kernel<<<blocks, kBlockThreads, 0, g_comm_stream>>>(a);
    check_launch("pushreduce_kernel");
  }
}

void launch_broadcast(const OpenedPeers& peers, int my_rank, int n_ranks, int root,
                      std::uint64_t seq, std::uint64_t push_seq, float* buf, int n) {
  (void)seq;
  CommArgs a = make_args(peers, my_rank, n_ranks, 1, 0, buf, nullptr, n, 0);
  const int blocks = blocks_for(n);
  a.push_seq = push_seq;
  g_push_total += static_cast<unsigned long long>(blocks);
  a.push_target = g_push_total;
  broadcast_kernel<<<blocks, kBlockThreads, 0, g_comm_stream>>>(a, root);
  check_launch("broadcast_kernel");
}

void launch_allgather(const OpenedPeers& peers, int my_rank, int n_ranks, int tp, int tp_rank,
                      std::uint64_t seq, std::uint64_t push_seq, const float* local, float* out,
                      int n_local) {
  (void)seq;
  CommArgs a = make_args(peers, my_rank, n_ranks, tp, tp_rank, const_cast<float*>(local), out,
                         n_local, 0);
  const int blocks = blocks_for(n_local * tp);
  a.push_seq = push_seq;
  g_push_total += static_cast<unsigned long long>(blocks);
  a.push_target = g_push_total;
  allgather_kernel<<<blocks, kBlockThreads, 0, g_comm_stream>>>(a);
  check_launch("allgather_kernel");
}

void launch_barrier(const OpenedPeers& peers, int my_rank, int n_ranks, std::uint64_t seq) {
  CommArgs a = make_args(peers, my_rank, n_ranks, 1, 0, nullptr, nullptr, 0, 0);
  a.barrier_seq = seq;
  barrier_kernel<<<1, 32, 0, g_comm_stream>>>(a);
  check_launch("barrier_kernel");
}

void set_comm_stream(void* stream) { g_comm_stream = reinterpret_cast<cudaStream_t>(stream); }
void* get_comm_stream() { return reinterpret_cast<void*>(g_comm_stream); }

void timing_enable(bool on) { g_timing_enabled = on; }
bool timing_enabled() { return g_timing_enabled; }

void timing_begin() {
  if (!g_timing_enabled) return;
  ensure_events();
  check_cuda(cudaEventRecord(g_ev_begin, 0), "cudaEventRecord(begin)");
}

double timing_end_us() {
  if (!g_timing_enabled) return 0.0;
  ensure_events();
  check_cuda(cudaEventRecord(g_ev_end, 0), "cudaEventRecord(end)");
  check_cuda(cudaEventSynchronize(g_ev_end), "cudaEventSynchronize");
  float ms = 0.0f;
  check_cuda(cudaEventElapsedTime(&ms, g_ev_begin, g_ev_end), "cudaEventElapsedTime");
  return static_cast<double>(ms) * 1000.0;
}

}  // namespace detail

// ---------------- P2P 自检 ----------------
std::string RankRuntime::probe_p2p(const std::vector<DeviceInfo>& devices) {
  // 探测过程会 cudaSetDevice 切换设备，结束时必须还原，否则调用方后续在本进程原设备上
  // 的集合通信 kernel 会在错误的 CUDA 上下文里访问 IPC 映射而 illegal memory access。
  int orig_device = -1;
  cudaGetDevice(&orig_device);
  std::string out;
  char buf[256];
  out += "p2p probe: " + std::to_string(devices.size()) + " device(s)\n";
  for (std::size_t i = 0; i < devices.size(); ++i) {
    for (std::size_t j = i + 1; j < devices.size(); ++j) {
      const int a = devices[i].id;
      const int b = devices[j].id;
      const bool can = detail::cuda_device_can_access_peer(a, b);
      std::snprintf(buf, sizeof(buf), "  dev%d <-> dev%d: canAccessPeer=%s", a, b,
                    can ? "yes" : "no");
      out += buf;
      if (can) {
        // 8 MiB 单次 cudaMemcpyPeer，预热 1 次 + 计时 5 次，报单次搬运 GB/s。
        constexpr std::size_t kBytes = 8u << 20;
        float* src = nullptr;
        float* dst = nullptr;
        cudaSetDevice(a);
        if (cudaMalloc(&src, kBytes) == cudaSuccess) {
          cudaMemset(src, 1, kBytes);  // 必须在 dev a 上操作自己的分配
          cudaSetDevice(b);
          if (cudaMalloc(&dst, kBytes) == cudaSuccess) {
            cudaMemcpyPeer(dst, b, src, a, kBytes);  // warmup
            cudaDeviceSynchronize();
            cudaEvent_t e0{}, e1{};
            cudaEventCreate(&e0);
            cudaEventCreate(&e1);
            cudaEventRecord(e0, 0);
            for (int k = 0; k < 5; ++k) cudaMemcpyPeer(dst, b, src, a, kBytes);
            cudaEventRecord(e1, 0);
            cudaEventSynchronize(e1);
            float ms = 0.0f;
            cudaEventElapsedTime(&ms, e0, e1);
            if (ms > 0.0f) {
              const double gbps = (static_cast<double>(kBytes) * 5.0) / (ms * 1e-3) / 1e9;
              std::snprintf(buf, sizeof(buf), " bw=%.1f GB/s (8MiB x5 memcpyPeer)", gbps);
              out += buf;
            }
            cudaEventDestroy(e0);
            cudaEventDestroy(e1);
            cudaSetDevice(b);
            cudaFree(dst);
          }
          cudaSetDevice(a);
          cudaFree(src);
        }
        cudaGetLastError();
      }
      out += "\n";
    }
  }
  if (orig_device >= 0) cudaSetDevice(orig_device);
  cudaGetLastError();
  return out;
}

}  // namespace pt10::parallel
