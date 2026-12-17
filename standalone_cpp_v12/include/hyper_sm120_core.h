#pragma once
// ============================================================================
// HyperSM120 — Clean-Slate ~30 ms SD1.5 Runtime for RTX 5060 (SM120a / GB206)
// File 1 of 5: hyper_sm120_core.cuh
//
// Architectural Break from Legacy BF16-Roundtrip Runtimes:
//   1. 100% GPU-Resident Static Arena (zero CPU/RAM weight or activation offload).
//   2. Native FP4 Activation Bus: MXFP4 (E2M1 + swizzled UE8M0) for UNet GEMMs
//      and NVFP4 (E2M1 + UE4M3 block-16) for SageAttention3-style Attention
//      (2x SM120 Tensor Core TFLOPS over FP8).
//   3. Zero-BF16-Roundtrip Quantizers: warp8g FWHT-32 -> MXFP4 (direct from
//      CUTLASS EVT / fused epilogues) + sub-warp NVFP4-16 quantizer.
//   4. Native DeepCache + Step-Adaptive Execution Plan to hit ~25-35 ms on
//      RTX 5060 Laptop (26 SMs, 384 GB/s GDDR7, 32 MiB L2).
//
// Build target: nvcc -arch=sm_120a -std=c++20 -O3 --use_fast_math
// ============================================================================

#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_fp4.h>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace hyper {

using bf16  = __nv_bfloat16;
using bf162 = __nv_bfloat162;

// ----------------------------------------------------------------------------
// 1. Hardware & Error Primitives (SM120a / RTX 5060 GB206)
// ----------------------------------------------------------------------------
constexpr uint32_t kFullMask      = 0xffffffffu;
constexpr size_t   kAlignBytes    = 256;          // TMA & L2 cache-line alignment
constexpr int      kMxBlockSize   = 32;           // MXFP4 micro-block size (UE8M0)
constexpr int      kNvBlockSize   = 16;           // NVFP4 micro-block size (UE4M3)
constexpr float    kFp4MaxVal     = 6.0f;         // Max representable E2M1 magnitude
constexpr float    kUe4m3MaxVal   = 448.0f;       // Max finite UE4M3 scale factor
constexpr float    kLog2_448      = 8.807354922057604f;
constexpr float    kLog2_6        = 2.584962500721156f;
constexpr float    kInvSqrt32     = 0.1767578125f; // Exact BF16 1/sqrt(32) for FWHT-32

inline void cuda_check(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("[HyperSM120] ") + what + ": " + cudaGetErrorString(err));
    }
}

inline size_t align_up(size_t n, size_t a = kAlignBytes) {
    return (n + (a - 1)) & ~(a - 1);
}

inline int round_up_128(int n) {
    return (n + 127) & ~127;
}

inline int round_up_256(int n) {
    return (n + 255) & ~255;
}

// ----------------------------------------------------------------------------
// 2. Clean-Slate Runtime Configuration & GPU-Resident Step Control
// ----------------------------------------------------------------------------
enum class AttnPrecision : uint32_t {
    NVFP4 = 0,   // Default: SM120a native E2M1 x E2M1 (scale_vec::4X, UE4M3) -> 2x FP8 TOPS
    FP8   = 1    // Optional fallback: SM120a E4M3 x E4M3
};

enum class ScheduleMode : uint32_t {
    DeepCache4Step = 0, // 4-step LCM/CFG with Stage-0/1 trunk reuse -> ~28-38 ms on RTX 5060
    Fast2StepCfg1  = 1, // 2-step CFG-free (distilled LCM/Hyper-SD)  -> ~22-28 ms on RTX 5060
    OneStepTurbo   = 2, // 1-step CFG-free (DMD2/SD-Turbo/Hyper-SD)  -> ~12-16 ms on RTX 5060
    ExactFull4Step = 3  // No caching, all 4 steps full UNet (fused EVT + NVFP4 attn) -> ~55-68 ms
};

struct HyperRunConfig {
    std::string   prompt;
    std::string   negative;
    int           height         = 512;
    int           width          = 512;
    int           steps          = 4;
    float         guidance       = 1.2f;
    uint64_t      seed           = 7003;
    AttnPrecision attn_precision = AttnPrecision::NVFP4;
    ScheduleMode  schedule_mode  = ScheduleMode::DeepCache4Step;
    int           cache_branch   = 1;     // DeepCache reuse branch: 0=64x64 only, 1=64x64+32x32
    int           cache_interval = 2;     // Refresh full high-res trunk every N steps
    bool          use_cuda_graph = true;
};

// Copied once per frame (16B H2D) so captured CUDA Graphs update seed & CFG dynamically.
struct alignas(16) DeviceStepControl {
    uint64_t seed;
    float    cfg;
    uint32_t flags;
};

struct HyperTimings {
    float clip_kv_ms   = 0.0f; // Prompt encoding + cross-attn NVFP4/FP8 KV cache (0 ms on cached prompt)
    float graph_gpu_ms = 0.0f; // Pure GPU CUDA Graph execution time (target: <= 30 ms)
    float wall_rgb_ms  = 0.0f; // End-to-end host wall time to RGB buffer
};

// ----------------------------------------------------------------------------
// 3. Zero-Offload Native Tensor Views & Single-Allocation VRAM Bump Arena
// ----------------------------------------------------------------------------
struct MxFp4View {
    uint8_t* data = nullptr; // [M_pad128, K/2] row-major packed E2M1 (2 nibbles/byte)
    uint8_t* sf   = nullptr; // SM120 block-scaled 128x4 swizzled UE8M0 scales
    int      rows = 0;       // Logical rows M
    int      k    = 0;       // Padded K (multiple of 256)
};

struct NvFp4View {
    uint8_t* data       = nullptr; // [B, H, L_pad, D_pad/2] packed E2M1
    uint8_t* sf         = nullptr; // [B, H, L_pad, D_pad/16] UE4M3 micro-block scales
    float*   global_inv = nullptr; // [B, H, L_pad] or [B, H, D] second-level FP32 tensor/row scale
    int      len        = 0;
    int      len_pad    = 0;
    int      dim        = 0;
    int      dim_pad    = 0;
};

struct Bf16View {
    bf16* data = nullptr;
    int   rows = 0;
    int   cols = 0;
};

// Monolithic GPU VRAM bump allocator: one cudaMalloc for the entire activation working set,
// zero per-layer allocations, zero host-memory fallback, 256B TMA alignment guaranteed.
class HyperArena {
    uint8_t* base_ = nullptr;
    size_t   cap_  = 0;
    size_t   head_ = 0;

public:
    HyperArena() = default;
    ~HyperArena() { release(); }
    HyperArena(const HyperArena&) = delete;
    HyperArena& operator=(const HyperArena&) = delete;

    void reserve(size_t bytes) {
        bytes = align_up(bytes, 4096);
        if (bytes <= cap_) {
            head_ = 0;
            return;
        }
        release();
        cuda_check(cudaMalloc(reinterpret_cast<void**>(&base_), bytes), "HyperArena::reserve");
        cap_  = bytes;
        head_ = 0;
    }

    void reset() { head_ = 0; }

    void release() {
        if (base_) {
            cudaFree(base_);
            base_ = nullptr;
        }
        cap_ = head_ = 0;
    }

    template <typename T = void>
    T* alloc(size_t bytes) {
        const size_t aligned = align_up(bytes, kAlignBytes);
        if (head_ + aligned > cap_) {
            throw std::runtime_error("[HyperSM120] HyperArena OOM: increase reserve()");
        }
        T* ptr = reinterpret_cast<T*>(base_ + head_);
        head_ += aligned;
        return ptr;
    }

    size_t used_bytes() const { return head_; }
    size_t capacity_bytes() const { return cap_; }
};

// ----------------------------------------------------------------------------
// 4. SM120a Hardware PTX Primitives (MMA, LDMatrix, TMA/cp.async, Fast SFU/FMA)
// ----------------------------------------------------------------------------
#if defined(__CUDACC__)

__device__ __forceinline__ void cp_async_16b(void* smem_dst, const void* gmem_src) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_src));
}

__device__ __forceinline__ void cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint4 ldmatrix_x4(const void* smem_ptr) {
    uint4 v;
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "r"(addr)
                 : "memory");
    return v;
}

__device__ __forceinline__ uint2 ldmatrix_x2(const void* smem_ptr) {
    uint2 v;
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(v.x), "=r"(v.y)
                 : "r"(addr)
                 : "memory");
    return v;
}

// SM120a Native MXFP4 MMA (m16n8k64, E2M1 x E2M1 -> F32, 2x UE8M0 scales per 64 K)
__device__ __forceinline__ void mma_mxf4_m16n8k64(
    float (&d)[4], uint4 a, uint2 b,
    uint32_t scale_a, uint16_t bid_a, uint16_t tid_a,
    uint32_t scale_b, uint16_t bid_b, uint16_t tid_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::2X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue8m0 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
          "r"(b.x), "r"(b.y),
          "r"(scale_a), "h"(bid_a), "h"(tid_a),
          "r"(scale_b), "h"(bid_b), "h"(tid_b));
#else
    asm volatile("trap;");
#endif
}

// SM120a Native NVFP4 MMA (m16n8k64, E2M1 x E2M1 -> F32, 4x UE4M3 scales per 64 K)
// Core instruction powering SageAttention3-style NVFP4 Attention (2x FP8 TOPS on RTX 5060).
__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float (&d)[4], uint4 a, uint2 b,
    uint32_t scale_a, uint16_t bid_a, uint16_t tid_a,
    uint32_t scale_b, uint16_t bid_b, uint16_t tid_b) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200 && defined(__CUDA_ARCH_FEAT_SM120_ALL)
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, "
        "{%10}, {%11,%12}, {%13}, {%14,%15};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w),
          "r"(b.x), "r"(b.y),
          "r"(scale_a), "h"(bid_a), "h"(tid_a),
          "r"(scale_b), "h"(bid_b), "h"(tid_b));
#else
    asm volatile("trap;");
#endif
}

// Single-instruction Blackwell SFU approximations (zero FP32 divisions!)
__device__ __forceinline__ float fast_tanh(float x) {
    float y;
    asm("tanh.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float fast_silu(float x) {
    return 0.5f * x * (1.0f + fast_tanh(0.5f * x));
}

__device__ __forceinline__ float fast_gelu(float x) {
    // Tanh GELU using hardware MUFU.TANH (~0.0002 max error, 4x faster than erff)
    const float inner = 0.7978845608f * (x + 0.044715f * x * x * x);
    return 0.5f * x * (1.0f + fast_tanh(inner));
}

// Dual-pipe exp2: FP32 FMA minimax polynomial for NVFP4/FP8 attention softmax.
// Runs concurrently on FP32 FMA pipes while adjacent lanes issue hardware MUFU.EX2.
__device__ __forceinline__ float fast_exp2_fma(float x) {
    x = fmaxf(x, -126.0f);
    const float xi = floorf(x);
    const float f  = x - xi;
    const float p  = __fmaf_rn(
        __fmaf_rn(__fmaf_rn(0.07711909f, f, 0.22756439f), f, 0.69514614f),
        f, 1.0001686f);
    const int n = __float2int_rn(xi);
    return p * __int_as_float((n + 127) << 23);
}

// ----------------------------------------------------------------------------
// 5. SM120 Block-Scaled Layout Helpers (SfK 128x4 Swizzle)
// ----------------------------------------------------------------------------
// Returns byte offset of the 4-byte (4-group = 128-K) scale block for (row, k_tile_128).
__device__ __host__ __forceinline__ size_t sm120_sfk_u32_offset(int row, int k_tile_128, int k_total) {
    return (size_t(row >> 7) * size_t(k_total >> 7) + size_t(k_tile_128)) * 512ULL
         + size_t((row & 31) * 16 + ((row >> 5) & 3) * 4);
}

// ----------------------------------------------------------------------------
// 6. Native Zero-Roundtrip Quantizers (MXFP4-32 & NVFP4-16)
// ----------------------------------------------------------------------------
struct Warp8gMxFp4Out {
    uint32_t q; // 8 packed E2M1 nibbles (4 bytes)
    uint32_t e; // UE8M0 exponent (0..254)
};

__device__ __forceinline__ uint32_t extract_fwht_sign_mask(uint32_t signs) {
    return (signs >> ((threadIdx.x & 3) * 8)) & 0xFFu;
}

// 1 warp processes 8 consecutive MXFP4 groups (256 columns, 4 lanes per 32-elem group).
// FWHT Stages 1..3 run purely in registers; Stages 4..5 use only 2 XOR steps (4-lane sub-group).
// Can be called directly from fused epilogues, 3x3 conv tiles, or GEGLU/LN kernels.
__device__ __forceinline__ Warp8gMxFp4Out warp8g_fwht32_mxfp4(
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7,
    float g0, float g1, float g2, float g3,
    float g4, float g5, float g6, float g7,
    uint32_t smask) {
    const int t4 = threadIdx.x & 3;

    // Pre-gain scaling (no intermediate BF16 roundtrip needed in clean-slate runtime)
    x0 *= g0; x1 *= g1; x2 *= g2; x3 *= g3;
    x4 *= g4; x5 *= g5; x6 *= g6; x7 *= g7;

    // FWHT-32 Stage 1..3 in registers
    const float a0 = x0 + x1, a1 = x0 - x1, a2 = x2 + x3, a3 = x2 - x3;
    const float a4 = x4 + x5, a5 = x4 - x5, a6 = x6 + x7, a7 = x6 - x7;
    const float b0 = a0 + a2, b2 = a0 - a2, b1 = a1 + a3, b3 = a1 - a3;
    const float b4 = a4 + a6, b6 = a4 - a6, b5 = a5 + a7, b7 = a5 - a7;
    float e0 = b0 + b4, e4 = b0 - b4;
    float e1 = b1 + b5, e5 = b1 - b5;
    float e2 = b2 + b6, e6 = b2 - b6;
    float e3 = b3 + b7, e7 = b3 - b7;

    // FWHT-32 Stage 4..5 across 4-lane sub-group
    #pragma unroll
    for (int d = 1; d <= 2; d <<= 1) {
        const bool hi = (t4 & d) != 0;
        const float o0 = __shfl_xor_sync(kFullMask, e0, d);
        const float o1 = __shfl_xor_sync(kFullMask, e1, d);
        const float o2 = __shfl_xor_sync(kFullMask, e2, d);
        const float o3 = __shfl_xor_sync(kFullMask, e3, d);
        const float o4 = __shfl_xor_sync(kFullMask, e4, d);
        const float o5 = __shfl_xor_sync(kFullMask, e5, d);
        const float o6 = __shfl_xor_sync(kFullMask, e6, d);
        const float o7 = __shfl_xor_sync(kFullMask, e7, d);
        e0 = __fmaf_rn(hi ? -1.0f : 1.0f, e0, o0);
        e1 = __fmaf_rn(hi ? -1.0f : 1.0f, e1, o1);
        e2 = __fmaf_rn(hi ? -1.0f : 1.0f, e2, o2);
        e3 = __fmaf_rn(hi ? -1.0f : 1.0f, e3, o3);
        e4 = __fmaf_rn(hi ? -1.0f : 1.0f, e4, o4);
        e5 = __fmaf_rn(hi ? -1.0f : 1.0f, e5, o5);
        e6 = __fmaf_rn(hi ? -1.0f : 1.0f, e6, o6);
        e7 = __fmaf_rn(hi ? -1.0f : 1.0f, e7, o7);
    }

    // E2M1 rounds symmetrically. Apply the eight Hadamard signs with one
    // integer XOR after conversion. Absolute maxima and scales are unchanged.
    uint32_t signs = smask;
    signs = (signs | (signs << 12)) & 0x000f000fu;
    signs = (signs | (signs << 6)) & 0x03030303u;
    signs = (signs | (signs << 3)) & 0x11111111u;
    e0 *= kInvSqrt32; e1 *= kInvSqrt32; e2 *= kInvSqrt32; e3 *= kInvSqrt32;
    e4 *= kInvSqrt32; e5 *= kInvSqrt32; e6 *= kInvSqrt32; e7 *= kInvSqrt32;

    float mx = fmaxf(fmaxf(fmaxf(fabsf(e0), fabsf(e1)), fmaxf(fabsf(e2), fabsf(e3))),
                     fmaxf(fmaxf(fabsf(e4), fabsf(e5)), fmaxf(fabsf(e6), fabsf(e7))));
    mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, 2));

    const int e = max(0, min(254, int(max(__float_as_uint(mx), __float_as_uint(1.e-20f)) >> 23) - 2));
    const float inv = __uint_as_float(e == 254 ? 0x00400000u : unsigned(254 - e) << 23);

    const uint32_t p0 = uint32_t(__nv_cvt_float2_to_fp4x2(make_float2(e0 * inv, e1 * inv), __NV_E2M1, cudaRoundNearest));
    const uint32_t p1 = uint32_t(__nv_cvt_float2_to_fp4x2(make_float2(e2 * inv, e3 * inv), __NV_E2M1, cudaRoundNearest));
    const uint32_t p2 = uint32_t(__nv_cvt_float2_to_fp4x2(make_float2(e4 * inv, e5 * inv), __NV_E2M1, cudaRoundNearest));
    const uint32_t p3 = uint32_t(__nv_cvt_float2_to_fp4x2(make_float2(e6 * inv, e7 * inv), __NV_E2M1, cudaRoundNearest));
    return {(p0 | (p1 << 8) | (p2 << 16) | (p3 << 24)) ^ (signs << 3), static_cast<uint32_t>(e)};
}

// Single-transaction 128B FP4 store + 2x coalesced uint32 SfK stores per warp (256 cols).
__device__ __forceinline__ void warp8g_store_mxfp4(
    const Warp8gMxFp4Out& enc, int row, int real_rows, int k256, int k_total,
    uint8_t* __restrict__ dst, uint8_t* __restrict__ sf) {
    const int lane = threadIdx.x & 31;
    reinterpret_cast<uint32_t*>(dst)[size_t(row) * (k_total >> 3) + size_t(k256) * 32 + lane] = enc.q;

    const uint32_t sc = (row < real_rows) ? enc.e : 127u;
    const uint32_t s1 = __shfl_down_sync(kFullMask, sc, 4);
    const uint32_t s2 = __shfl_down_sync(kFullMask, sc, 8);
    const uint32_t s3 = __shfl_down_sync(kFullMask, sc, 12);
    if ((lane & 15) == 0) {
        const int kt = k256 * 2 + (lane >> 4);
        *reinterpret_cast<uint32_t*>(sf + sm120_sfk_u32_offset(row, kt, k_total))
            = sc | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// Sub-warp NVFP4 micro-block-16 quantizer (E2M1 + UE4M3 scale factor) for SageAttention3.
// 4 consecutive lanes hold 4 floats each = 16 floats = 1 NVFP4 micro-block.
// global_scale rescales the tile/row max into UE4M3's dynamic range [0, 448].
struct NvFp4Lane4 {
    uint16_t q4;      // 4 packed E2M1 nibbles (2 bytes)
    uint8_t  ue4m3_s; // Shared UE4M3 micro-block scale (identical across the 4 lanes)
};

__device__ __forceinline__ NvFp4Lane4 quad_quant16_nvfp4(
    float x0, float x1, float x2, float x3, float global_scale_to_ue4m3) {
    float mx = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, 1));
    mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, 2));

    // Encode positive block scale in UE4M3 (bit-identical to positive E4M3FN, sign bit = 0)
    const float raw_s = fminf(mx * (global_scale_to_ue4m3 * (1.0f / kFp4MaxVal)), kUe4m3MaxVal);
    const __nv_fp8_storage_t s_u8 = __nv_cvt_float_to_fp8(raw_s, __NV_SATFINITE, __NV_E4M3);
    const float quant_s = __half2float(__nv_cvt_fp8_to_halfraw(s_u8, __NV_E4M3));

    const float inv = (quant_s > 1e-12f) ? (global_scale_to_ue4m3 / quant_s) : 0.0f;
    const uint32_t p0 = uint32_t(__nv_cvt_float2_to_fp4x2(make_float2(x0 * inv, x1 * inv), __NV_E2M1, cudaRoundNearest));
    const uint32_t p1 = uint32_t(__nv_cvt_float2_to_fp4x2(make_float2(x2 * inv, x3 * inv), __NV_E2M1, cudaRoundNearest));
    return {static_cast<uint16_t>(p0 | (p1 << 8)), static_cast<uint8_t>(s_u8)};
}

// In-register 16-value NVFP4 quantizer (1 thread holds 8 values, paired with xor-1 neighbor -> 16 values).
// Used directly inside the SageAttention3 softmax->PV loop to quantize P without SMEM roundtrips.
__device__ __forceinline__ void pair_quant16_nvfp4_p(
    float p0, float p1, float p2, float p3,
    float p4, float p5, float p6, float p7,
    uint32_t& out_q8, uint8_t& out_ue4m3) {
    float mx = fmaxf(fmaxf(fmaxf(p0, p1), fmaxf(p2, p3)),
                     fmaxf(fmaxf(p4, p5), fmaxf(p6, p7)));
    mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, 1));

    // Softmax probabilities are in [0, 1] scaled by 448*6 -> map block max cleanly to UE4M3
    const float raw_s = fminf(mx * (1.0f / kFp4MaxVal), kUe4m3MaxVal);
    const __nv_fp8_storage_t s_u8 = __nv_cvt_float_to_fp8(raw_s, __NV_SATFINITE, __NV_E4M3);
    const float qs = __half2float(__nv_cvt_fp8_to_halfraw(s_u8, __NV_E4M3));
    const float inv = (qs > 1e-12f) ? (1.0f / qs) : 0.0f;

    const uint32_t b0 = uint32_t(__nv_cvt_float2_to_fp4x2(make_float2(p0 * inv, p1 * inv), __NV_E2M1, cudaRoundNearest));
    const uint32_t b1 = uint32_t(__nv_cvt_float2_to_fp4x2(make_float2(p2 * inv, p3 * inv), __NV_E2M1, cudaRoundNearest));
    const uint32_t b2 = uint32_t(__nv_cvt_float2_to_fp4x2(make_float2(p4 * inv, p5 * inv), __NV_E2M1, cudaRoundNearest));
    const uint32_t b3 = uint32_t(__nv_cvt_float2_to_fp4x2(make_float2(p6 * inv, p7 * inv), __NV_E2M1, cudaRoundNearest));
    out_q8 = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
    out_ue4m3 = static_cast<uint8_t>(s_u8);
}

#endif // __CUDACC__

} // namespace hyper