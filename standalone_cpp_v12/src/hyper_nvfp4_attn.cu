// ============================================================================
// HyperSM120 — Clean-Slate V10 Novel Runtime for RTX 5060 (SM120a / GB206)
// File 1 of 2: hyper_nvfp4_attn.cu
//   (SpargeAttn Stage-1 Cosine-Gated Pooled Block Mask + Stage-2 PV-Skip
//    + FlashAttention-4 Deferred Softmax Rescaling + Arbitrary-128 ToMeSD Len)
//
// Novel Optimizations for 8-Step Full-Quality SD1.5 Inference:
//   1. SpargeAttn Stage-1 (Cosine-Gated Pooled Block Mask, len >= 1024):
//        - Mean-pools Q (128-tok blocks) & K (64-tok blocks) + computes intra-block
//          cosine self-similarity (sim_q, sim_k).
//        - High-variance / sharp-edge blocks (sim < sim_gate) and local diagonal
//          neighborhoods are ALWAYS kept; dead global tiles (S_pool < max - tau)
//          are compacted out of the CTA's active-tile list before the mainloop:
//          ZERO cp.async, ZERO ldmatrix, ZERO QK^T MMAs, ZERO PV MMAs!
//        - Runtime A/B toggle: HYPER_SPARGE_S1=1 (default on) / 0 (off).
//   2. SpargeAttn Stage-2 Warp-Uniform Online-Softmax PV-Skip (2^-9 < 0.2%).
//   3. FlashAttention-4 Deferred Softmax Rescaling (exact math, skips ~75-85%
//      of O/den rescalings; probability base shifted to log2(1344)).
//   4. Ready for ToMeSD: supports any sequence length `len` that is a multiple
//      of 128 (e.g. 4096, 3072, 2560, 1024, 768, 256) with zero recompilation.
//   5. 100% GPU-resident scratch (zero CPU/RAM offload).
// ============================================================================

#include "hyper_sm120_core.h"
#include <cuda_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace hyper {

// ----------------------------------------------------------------------------
// 0. Public Entry Point Declarations (linked by hyper_unet_graph.cu)
// ----------------------------------------------------------------------------
void hyper_self_attn_nvfp4(const bf16* q, const bf16* k, const bf16* v, bf16* out,
                           int batch, int len, int head_dim, cudaStream_t stream);
void hyper_quant_cross_kv_nvfp4(int layer_idx, const bf16* k, const bf16* v,
                                int batch_ctx, int head_dim, cudaStream_t stream);
void hyper_cross_attn_77_nvfp4(int layer_idx, const bf16* q, bf16* out,
                               int batch, int kv_batch, int len_q, int head_dim,
                               cudaStream_t stream);
void hyper_attn_release();

namespace attn_nv4 {

constexpr float kLog2_448x6       = kLog2_448 + kLog2_6; // log2(2688.0) = 11.3923174228f
constexpr float kRescaleThreshold = 1.0f;                // FA4 deferred rescale margin (log2)
constexpr float kLog2_Deferred    = kLog2_448x6 - kRescaleThreshold; // log2(1344.0)
constexpr float kPvSkipTau        = 9.0f;                // SpargeAttn Stage-2 skip threshold

static int env_int(const char* name, int def_val) {
#ifdef _WIN32
    char* val = nullptr;
    size_t len = 0;
    if (_dupenv_s(&val, &len, name) != 0 || !val) return def_val;
    const int out = std::atoi(val);
    std::free(val);
    return out;
#else
    const char* val = std::getenv(name);
    return val ? std::atoi(val) : def_val;
#endif
}

static float env_float(const char* name, float def_val) {
#ifdef _WIN32
    char* val = nullptr;
    size_t len = 0;
    if (_dupenv_s(&val, &len, name) != 0 || !val) return def_val;
    const float out = float(std::atof(val));
    std::free(val);
    return out;
#else
    const char* val = std::getenv(name);
    return val ? float(std::atof(val)) : def_val;
#endif
}

__device__ __forceinline__ int k_orig_to_mma64(int k) {
    const int b5  = (k >> 5) & 1;
    const int u   = (k >> 3) & 3;
    const int sub = (k >> 1) & 3;
    const int r   = k & 1;
    return (b5 << 5) | (sub << 3) | (u << 1) | r;
}

__device__ __forceinline__ uint32_t pack_f2_bf16x2(float f0, float f1) {
    const bf162 v = __floats2bfloat162_rn(f0, f1);
    return *reinterpret_cast<const uint32_t*>(&v);
}

__device__ __forceinline__ float exp2_deg2_fma(float x) {
    x = fmaxf(x, -126.0f);
    const float xi = floorf(x);
    const float f  = x - xi;
    const float p  = __fmaf_rn(__fmaf_rn(0.33566278f, f, 0.65609932f), f, 1.00274563f);
    const int   n  = __float2int_rn(xi);
    return p * __int_as_float((n + 127) << 23);
}

__device__ __forceinline__ float fast_rcp_pos(float x) {
    return (x > 1e-12f) ? (1.0f / x) : 0.0f;
}

__device__ __forceinline__ void cvt_two_scales_ue4m3(
    float mx_a, float mx_b,
    uint32_t& s_a_u8, uint32_t& s_b_u8,
    float& inv_a, float& inv_b) {
    const uint16_t packed = __nv_cvt_float2_to_fp8x2(
        make_float2(mx_a * (1.0f / kFp4MaxVal), mx_b * (1.0f / kFp4MaxVal)),
        __NV_SATFINITE, __NV_E4M3);
    const __half2_raw h2_raw = __nv_cvt_fp8x2_to_halfraw2(packed, __NV_E4M3);
    const float2 qs = __half22float2(*reinterpret_cast<const __half2*>(&h2_raw));
    s_a_u8 = packed & 0xFFu;
    s_b_u8 = packed >> 8;
    inv_a  = fast_rcp_pos(qs.x);
    inv_b  = fast_rcp_pos(qs.y);
}

__device__ __forceinline__ uint32_t pack_f8_e2m1(
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7,
    float inv) {
    const uint32_t b0 = uint32_t(__nv_cvt_float2_to_fp4x2(make_float2(x0 * inv, x1 * inv), __NV_E2M1, cudaRoundNearest));
    const uint32_t b1 = uint32_t(__nv_cvt_float2_to_fp4x2(make_float2(x2 * inv, x3 * inv), __NV_E2M1, cudaRoundNearest));
    const uint32_t b2 = uint32_t(__nv_cvt_float2_to_fp4x2(make_float2(x4 * inv, x5 * inv), __NV_E2M1, cudaRoundNearest));
    const uint32_t b3 = uint32_t(__nv_cvt_float2_to_fp4x2(make_float2(x6 * inv, x7 * inv), __NV_E2M1, cudaRoundNearest));
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
}

__device__ __forceinline__ void quant_block16_pair(
    float x0, float x1, float x2, float x3,
    float x4, float x5, float x6, float x7,
    uint32_t& out_q8, uint32_t& out_ue4m3) {
    float mx = fmaxf(fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3))),
                     fmaxf(fmaxf(fabsf(x4), fabsf(x5)), fmaxf(fabsf(x6), fabsf(x7))));
    mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, 1));

    const __nv_fp8_storage_t s_u8 = __nv_cvt_float_to_fp8(mx * (1.0f / kFp4MaxVal), __NV_SATFINITE, __NV_E4M3);
    const float qs  = __half2float(__nv_cvt_fp8_to_halfraw(s_u8, __NV_E4M3));
    const float inv = fast_rcp_pos(qs);
    out_q8    = pack_f8_e2m1(x0, x1, x2, x3, x4, x5, x6, x7, inv);
    out_ue4m3 = static_cast<uint32_t>(s_u8);
}

__device__ __forceinline__ uint32_t pack_chunk64_scales(uint32_t s_lo, uint32_t s_hi) {
    const uint32_t s1 = __shfl_xor_sync(kFullMask, s_lo, 2);
    const uint32_t s3 = __shfl_xor_sync(kFullMask, s_hi, 2);
    return s_lo | (s1 << 8) | (s_hi << 16) | (s3 << 24);
}

__device__ __forceinline__ void load_bf16x8_clamped(const bf16* ptr, int off, int D, float (&out)[8]) {
    if (off + 8 <= D) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(ptr + off));
        const auto* p2 = reinterpret_cast<const bf162*>(&v);
        const float2 f0 = __bfloat1622float2(p2[0]);
        const float2 f1 = __bfloat1622float2(p2[1]);
        const float2 f2 = __bfloat1622float2(p2[2]);
        const float2 f3 = __bfloat1622float2(p2[3]);
        out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
        out[4] = f2.x; out[5] = f2.y; out[6] = f3.x; out[7] = f3.y;
    } else {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            out[i] = (off + i < D) ? __bfloat162float(__ldg(ptr + off + i)) : 0.0f;
        }
    }
}

template <int D, int CHUNKS>
__device__ __forceinline__ void load_quant_q_row_nvfp4(
    const bf16* q_row, int sub,
    uint32_t (&q_lo)[CHUNKS], uint32_t (&q_hi)[CHUNKS],
    uint32_t (&sq)[CHUNKS], float& iq) {
    float v_lo[CHUNKS][8];
    float v_hi[CHUNKS][8];
    float mx_row = 0.0f;

    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        load_bf16x8_clamped(q_row, c * 64 + sub * 8,      D, v_lo[c]);
        load_bf16x8_clamped(q_row, c * 64 + 32 + sub * 8, D, v_hi[c]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            mx_row = fmaxf(mx_row, fmaxf(fabsf(v_lo[c][i]), fabsf(v_hi[c][i])));
        }
    }
    mx_row = fmaxf(mx_row, __shfl_xor_sync(kFullMask, mx_row, 1));
    mx_row = fmaxf(mx_row, __shfl_xor_sync(kFullMask, mx_row, 2));

    const float g_row = (mx_row > 1e-10f) ? ((kUe4m3MaxVal * kFp4MaxVal) / mx_row) : 0.0f;
    float sc = (mx_row > 1e-10f) ? (mx_row / (kUe4m3MaxVal * kFp4MaxVal)) : 0.0f;
    sc *= rsqrtf(float(D)) * 1.4426950408889634f;
    iq = sc;

    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        float mx_lo = 0.0f, mx_hi = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v_lo[c][i] *= g_row;
            v_hi[c][i] *= g_row;
            mx_lo = fmaxf(mx_lo, fabsf(v_lo[c][i]));
            mx_hi = fmaxf(mx_hi, fabsf(v_hi[c][i]));
        }
        mx_lo = fmaxf(mx_lo, __shfl_xor_sync(kFullMask, mx_lo, 1));
        mx_hi = fmaxf(mx_hi, __shfl_xor_sync(kFullMask, mx_hi, 1));

        uint32_t s_lo = 0u, s_hi = 0u;
        float inv_lo = 0.0f, inv_hi = 0.0f;
        cvt_two_scales_ue4m3(mx_lo, mx_hi, s_lo, s_hi, inv_lo, inv_hi);
        q_lo[c] = pack_f8_e2m1(v_lo[c][0], v_lo[c][1], v_lo[c][2], v_lo[c][3],
                               v_lo[c][4], v_lo[c][5], v_lo[c][6], v_lo[c][7], inv_lo);
        q_hi[c] = pack_f8_e2m1(v_hi[c][0], v_hi[c][1], v_hi[c][2], v_hi[c][3],
                               v_hi[c][4], v_hi[c][5], v_hi[c][6], v_hi[c][7], inv_hi);
        sq[c]   = pack_chunk64_scales(s_lo, s_hi);
    }
}

__device__ __forceinline__ void pack_p64_nvfp4_fast(
    const float (&s)[8][4], int sub, uint4& p_out, uint32_t& sp_out) {
    float mx0_lo = fmaxf(fmaxf(fmaxf(s[0][0], s[0][1]), fmaxf(s[1][0], s[1][1])),
                         fmaxf(fmaxf(s[2][0], s[2][1]), fmaxf(s[3][0], s[3][1])));
    float mx1_lo = fmaxf(fmaxf(fmaxf(s[0][2], s[0][3]), fmaxf(s[1][2], s[1][3])),
                         fmaxf(fmaxf(s[2][2], s[2][3]), fmaxf(s[3][2], s[3][3])));
    float mx0_hi = fmaxf(fmaxf(fmaxf(s[4][0], s[4][1]), fmaxf(s[5][0], s[5][1])),
                         fmaxf(fmaxf(s[6][0], s[6][1]), fmaxf(s[7][0], s[7][1])));
    float mx1_hi = fmaxf(fmaxf(fmaxf(s[4][2], s[4][3]), fmaxf(s[5][2], s[5][3])),
                         fmaxf(fmaxf(s[6][2], s[6][3]), fmaxf(s[7][2], s[7][3])));

    mx0_lo = fmaxf(mx0_lo, __shfl_xor_sync(kFullMask, mx0_lo, 1));
    mx1_lo = fmaxf(mx1_lo, __shfl_xor_sync(kFullMask, mx1_lo, 1));
    mx0_hi = fmaxf(mx0_hi, __shfl_xor_sync(kFullMask, mx0_hi, 1));
    mx1_hi = fmaxf(mx1_hi, __shfl_xor_sync(kFullMask, mx1_hi, 1));

    uint32_t s0_lo, s1_lo, s0_hi, s1_hi;
    float inv0_lo, inv1_lo, inv0_hi, inv1_hi;
    cvt_two_scales_ue4m3(mx0_lo, mx1_lo, s0_lo, s1_lo, inv0_lo, inv1_lo);
    cvt_two_scales_ue4m3(mx0_hi, mx1_hi, s0_hi, s1_hi, inv0_hi, inv1_hi);

    p_out.x = pack_f8_e2m1(s[0][0], s[0][1], s[1][0], s[1][1], s[2][0], s[2][1], s[3][0], s[3][1], inv0_lo);
    p_out.y = pack_f8_e2m1(s[0][2], s[0][3], s[1][2], s[1][3], s[2][2], s[2][3], s[3][2], s[3][3], inv1_lo);
    p_out.z = pack_f8_e2m1(s[4][0], s[4][1], s[5][0], s[5][1], s[6][0], s[6][1], s[7][0], s[7][1], inv0_hi);
    p_out.w = pack_f8_e2m1(s[4][2], s[4][3], s[5][2], s[5][3], s[6][2], s[6][3], s[7][2], s[7][3], inv1_hi);

    const uint32_t my_lo = (sub & 1) ? s1_lo : s0_lo;
    const uint32_t my_hi = (sub & 1) ? s1_hi : s0_hi;
    sp_out = pack_chunk64_scales(my_lo, my_hi);
}

__device__ __forceinline__ void pack_p16_tail_nvfp4_fast(
    const float (&s8)[4], const float (&s9)[4], int sub, uint4& p_out, uint32_t& sp_out) {
    float mx0 = fmaxf(fmaxf(s8[0], s8[1]), fmaxf(s9[0], s9[1]));
    float mx1 = fmaxf(fmaxf(s8[2], s8[3]), fmaxf(s9[2], s9[3]));
    mx0 = fmaxf(mx0, __shfl_xor_sync(kFullMask, mx0, 1));
    mx1 = fmaxf(mx1, __shfl_xor_sync(kFullMask, mx1, 1));

    uint32_t s0_lo, s1_lo;
    float inv0_lo, inv1_lo;
    cvt_two_scales_ue4m3(mx0, mx1, s0_lo, s1_lo, inv0_lo, inv1_lo);

    p_out.x = pack_f8_e2m1(s8[0], s8[1], s9[0], s9[1], 0.0f, 0.0f, 0.0f, 0.0f, inv0_lo);
    p_out.y = pack_f8_e2m1(s8[2], s8[3], s9[2], s9[3], 0.0f, 0.0f, 0.0f, 0.0f, inv1_lo);
    p_out.z = 0u;
    p_out.w = 0u;

    const uint32_t my_lo = (sub & 1) ? s1_lo : s0_lo;
    sp_out = pack_chunk64_scales(my_lo, 0u);
}

// ----------------------------------------------------------------------------
// 1. GPU-Resident Scratch & 16-Layer Cross-Attention NVFP4 KV Cache
// ----------------------------------------------------------------------------
struct NvFp4Scratch {
    HyperArena arena;
    uint8_t*   k4        = nullptr;
    uint32_t*  sk        = nullptr;
    float*     ik        = nullptr;
    uint8_t*   vt4       = nullptr;
    uint32_t*  svt       = nullptr;
    float*     iv        = nullptr;
    uint32_t*  iv_max    = nullptr;
    // SpargeAttn Stage-1 pooled buffers (max 32 Q-blocks, 64 K-blocks per head)
    float*     q_pool    = nullptr; // [BH, NQ, D]
    float*     k_pool    = nullptr; // [BH, NK, D]
    float*     q_sim     = nullptr; // [BH, NQ]
    float*     k_sim     = nullptr; // [BH, NK]
    uint64_t*  tile_mask = nullptr; // [BH, NQ] bitmask of active K-tiles (up to 64)
    size_t     cap_bytes = 0;

    void ensure(int batch, int len_pad, int d, int d_pad) {
        const size_t bh = size_t(batch) * 8;
        const size_t chunks = size_t(d_pad / 64);
        const size_t nq = size_t((len_pad + 127) / 128);
        const size_t nk = size_t((len_pad + 63) / 64);

        const size_t need_k4  = align_up(bh * len_pad * (d_pad / 2));
        const size_t need_sk  = align_up(bh * len_pad * chunks * sizeof(uint32_t));
        const size_t need_ik  = align_up(bh * len_pad * sizeof(float));
        const size_t need_vt4 = align_up(bh * d * (len_pad / 2));
        const size_t need_svt = align_up(bh * nk * d * sizeof(uint32_t));
        const size_t need_iv  = align_up(bh * d * sizeof(float));
        const size_t need_mx  = align_up(bh * d * sizeof(uint32_t));
        const size_t need_qp  = align_up(bh * nq * d * sizeof(float));
        const size_t need_kp  = align_up(bh * nk * d * sizeof(float));
        const size_t need_qs  = align_up(bh * nq * sizeof(float));
        const size_t need_ks  = align_up(bh * nk * sizeof(float));
        const size_t need_tm  = align_up(bh * nq * sizeof(uint64_t));

        const size_t total = std::max(
            need_k4 + need_sk + need_ik + need_vt4 + need_svt + need_iv + need_mx
            + need_qp + need_kp + need_qs + need_ks + need_tm,
            size_t(16 * 1024 * 1024));
        if (total > cap_bytes) {
            arena.reserve(total);
            cap_bytes = total;
        }
        arena.reset();
        k4        = arena.alloc<uint8_t>(need_k4);
        sk        = arena.alloc<uint32_t>(need_sk);
        ik        = arena.alloc<float>(need_ik);
        vt4       = arena.alloc<uint8_t>(need_vt4);
        svt       = arena.alloc<uint32_t>(need_svt);
        iv        = arena.alloc<float>(need_iv);
        iv_max    = arena.alloc<uint32_t>(need_mx);
        q_pool    = arena.alloc<float>(need_qp);
        k_pool    = arena.alloc<float>(need_kp);
        q_sim     = arena.alloc<float>(need_qs);
        k_sim     = arena.alloc<float>(need_ks);
        tile_mask = arena.alloc<uint64_t>(need_tm);
    }
    void release() {
        arena.release();
        k4 = vt4 = nullptr;
        sk = svt = iv_max = nullptr;
        ik = iv = q_pool = k_pool = q_sim = k_sim = nullptr;
        tile_mask = nullptr;
        cap_bytes = 0;
    }
};

struct CrossKvNvFp4Slot {
    HyperArena arena;
    uint8_t*   k4  = nullptr;
    uint32_t*  sk  = nullptr;
    float*     ik  = nullptr;
    uint8_t*   vt4 = nullptr;
    uint32_t*  svt = nullptr;
    float*     iv  = nullptr;
    int        alloc_d = 0;

    void ensure(int d, int d_pad) {
        if (alloc_d == d) return;
        const size_t bh = 16;
        const size_t chunks = size_t(d_pad / 64);
        const size_t b_k4  = align_up(bh * 128 * (d_pad / 2));
        const size_t b_sk  = align_up(bh * 128 * chunks * sizeof(uint32_t));
        const size_t b_ik  = align_up(bh * 128 * sizeof(float));
        const size_t b_vt4 = align_up(bh * d * 64);
        const size_t b_svt = align_up(bh * 2 * d * sizeof(uint32_t));
        const size_t b_iv  = align_up(bh * d * sizeof(float));
        arena.reserve(b_k4 + b_sk + b_ik + b_vt4 + b_svt + b_iv);
        k4  = arena.alloc<uint8_t>(b_k4);
        sk  = arena.alloc<uint32_t>(b_sk);
        ik  = arena.alloc<float>(b_ik);
        vt4 = arena.alloc<uint8_t>(b_vt4);
        svt = arena.alloc<uint32_t>(b_svt);
        iv  = arena.alloc<float>(b_iv);
        alloc_d = d;
    }
    void release() {
        arena.release();
        k4 = vt4 = nullptr;
        sk = svt = nullptr;
        ik = iv = nullptr;
        alloc_d = 0;
    }
};

static NvFp4Scratch     g_nv4_scratch;
static CrossKvNvFp4Slot g_cross_nv4[16];

// ----------------------------------------------------------------------------
// 2. SpargeAttn Stage-1 Kernels: Mean Pool + Cosine Self-Similarity + Block Mask
// ----------------------------------------------------------------------------
// Computes block mean and intra-block cosine self-similarity:
//   sim = ||mean(x)|| / mean(||x||) in [0, 1] (fast 1-pass proxy for average
//   pairwise cosine similarity inside the block; 1.0 = uniform, <0.6 = sharp edge).
template <int D, int BLK_TOK>
__global__ void __launch_bounds__(128) sparge_pool_block_kernel(
    const bf16* __restrict__ X, float* __restrict__ X_pool, float* __restrict__ X_sim,
    int len) {
    constexpr int C = 8 * D;
    const int blk   = blockIdx.x;
    const int head  = blockIdx.y;
    const int batch = blockIdx.z;
    const int bh    = batch * 8 + head;
    const int tid   = threadIdx.x;
    const int num_blks = len / BLK_TOK;

    __shared__ float sMean[D];
    __shared__ float sNormSum;
    if (tid < D) sMean[tid] = 0.0f;
    if (tid == 0) sNormSum = 0.0f;
    __syncthreads();

    // 1. Accumulate per-channel sum & per-token L2 norm
    const bf16* base = X + (size_t(batch) * len + blk * BLK_TOK) * C + head * D;
    if (tid < D) {
        float sum_c = 0.0f;
        for (int t = 0; t < BLK_TOK; ++t) {
            sum_c += __bfloat162float(__ldg(&base[size_t(t) * C + tid]));
        }
        const float mean_c = sum_c * (1.0f / float(BLK_TOK));
        sMean[tid] = mean_c;
        X_pool[(size_t(bh) * num_blks + blk) * D + tid] = mean_c;
    }

    // Threads 0..BLK_TOK-1 compute each token's L2 norm in parallel
    float my_norm = 0.0f;
    if (tid < BLK_TOK) {
        const bf16* row = base + size_t(tid) * C;
        float sq = 0.0f;
        for (int d = 0; d < D; d += 2) {
            const float2 f = __bfloat1622float2(*reinterpret_cast<const bf162*>(row + d));
            sq += f.x * f.x + f.y * f.y;
        }
        my_norm = sqrtf(sq + 1e-12f);
    }
    // Warp reduction of token norms
    const int lane = tid & 31, warp = tid >> 5;
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) my_norm += __shfl_xor_sync(kFullMask, my_norm, d);
    __shared__ float sW[4];
    if (lane == 0) sW[warp] = my_norm;
    __syncthreads();

    if (tid == 0) {
        const float avg_tok_norm = (sW[0] + sW[1] + sW[2] + sW[3]) * (1.0f / float(BLK_TOK));
        float mean_sq = 0.0f;
        for (int d = 0; d < D; ++d) mean_sq += sMean[d] * sMean[d];
        const float mean_norm = sqrtf(mean_sq + 1e-12f);
        X_sim[size_t(bh) * num_blks + blk] = fminf(1.0f, mean_norm / fmaxf(avg_tok_norm, 1e-6f));
    }
}

// 1 CTA per (head, batch): computes NQ x NK pooled scores and emits uint64_t bitmask per Q-block.
template <int D>
__global__ void __launch_bounds__(256) sparge_build_mask_kernel(
    const float* __restrict__ q_pool, const float* __restrict__ k_pool,
    const float* __restrict__ q_sim,  const float* __restrict__ k_sim,
    uint64_t* __restrict__ tile_mask, int nq, int nk,
    float stage1_tau_log2, float sim_gate) {
    const int head  = blockIdx.x;
    const int batch = blockIdx.y;
    const int bh    = batch * 8 + head;
    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;

    const float* qp = q_pool + size_t(bh) * nq * D;
    const float* kp = k_pool + size_t(bh) * nk * D;
    const float* qs = q_sim  + size_t(bh) * nq;
    const float* ks = k_sim  + size_t(bh) * nk;
    uint64_t*    tm = tile_mask + size_t(bh) * nq;

    const float scale_log2 = rsqrtf(float(D)) * 1.4426950408889634f;

    // Each warp processes 1 Q-block at a time across all NK (<= 64) K-blocks
    for (int qb = warp; qb < nq; qb += 8) {
        const float sq_val = __ldg(&qs[qb]);
        const bool q_sharp = (sq_val < sim_gate);

        // 32 lanes cover up to 64 K-blocks (2 K-blocks per lane: lane and lane + 32)
        float s0 = -INFINITY, s1 = -INFINITY;
        if (lane < nk) {
            float dot = 0.0f;
            const float* qr = qp + qb * D;
            const float* kr = kp + lane * D;
            #pragma unroll 4
            for (int d = 0; d < D; ++d) dot += qr[d] * kr[d];
            s0 = dot * scale_log2;
        }
        if (lane + 32 < nk) {
            float dot = 0.0f;
            const float* qr = qp + qb * D;
            const float* kr = kp + (lane + 32) * D;
            #pragma unroll 4
            for (int d = 0; d < D; ++d) dot += qr[d] * kr[d];
            s1 = dot * scale_log2;
        }

        float mx = fmaxf(s0, s1);
        #pragma unroll
        for (int d = 16; d >= 1; d >>= 1) mx = fmaxf(mx, __shfl_xor_sync(kFullMask, mx, d));
        const float thresh = mx - stage1_tau_log2;

        // Always keep local spatial diagonal (kb == 2*qb, 2*qb+1), sharp blocks, or high-score tiles
        bool keep0 = false, keep1 = false;
        if (lane < nk) {
            const bool local = (lane == qb * 2 || lane == qb * 2 + 1);
            keep0 = local || q_sharp || (__ldg(&ks[lane]) < sim_gate) || (s0 >= thresh);
        }
        if (lane + 32 < nk) {
            const int k1 = lane + 32;
            const bool local = (k1 == qb * 2 || k1 == qb * 2 + 1);
            keep1 = local || q_sharp || (__ldg(&ks[k1]) < sim_gate) || (s1 >= thresh);
        }

        const uint32_t lo_bits = __ballot_sync(kFullMask, keep0);
        const uint32_t hi_bits = __ballot_sync(kFullMask, keep1);
        if (lane == 0) {
            tm[qb] = uint64_t(lo_bits) | (uint64_t(hi_bits) << 32);
        }
    }
}

// ----------------------------------------------------------------------------
// 3. Kernel 1A: Per-Row K -> NVFP4 [B, 8, L_pad, D_PAD/2] + UE4M3 Sk + FP32 Ik
// ----------------------------------------------------------------------------
template <int D, int D_PAD>
__global__ void __launch_bounds__(256) quant_k_nvfp4_kernel(
    const bf16* __restrict__ K, uint8_t* __restrict__ K4,
    uint32_t* __restrict__ Sk, float* __restrict__ Ik,
    int len, int len_pad) {
    constexpr int C       = 8 * D;
    constexpr int CHUNKS  = D_PAD / 64;
    constexpr int K_BYTES = D_PAD / 2;

    const int head  = blockIdx.y;
    const int batch = blockIdx.z;
    const int row   = blockIdx.x * 64 + (threadIdx.x >> 2);
    const int sub   = threadIdx.x & 3;
    if (row >= len_pad) return;

    const size_t row_idx = size_t(batch * 8 + head) * len_pad + row;
    uint8_t*  dst_k  = K4 + row_idx * K_BYTES;
    uint32_t* dst_sk = Sk + row_idx * CHUNKS;
    float*    dst_ik = Ik + row_idx;

    if (row >= len) {
        #pragma unroll
        for (int c = 0; c < CHUNKS; ++c) {
            *reinterpret_cast<uint32_t*>(dst_k + c * 32 + sub * 4)      = 0u;
            *reinterpret_cast<uint32_t*>(dst_k + c * 32 + 16 + sub * 4) = 0u;
            if (sub == 0) dst_sk[c] = 0u;
        }
        if (sub == 0) *dst_ik = 0.0f;
        return;
    }

    const bf16* src = K + (size_t(batch) * len + row) * C + head * D;
    float v_lo[CHUNKS][8];
    float v_hi[CHUNKS][8];
    float mx_row = 0.0f;
    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        load_bf16x8_clamped(src, c * 64 + sub * 8,      D, v_lo[c]);
        load_bf16x8_clamped(src, c * 64 + 32 + sub * 8, D, v_hi[c]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            mx_row = fmaxf(mx_row, fmaxf(fabsf(v_lo[c][i]), fabsf(v_hi[c][i])));
        }
    }
    mx_row = fmaxf(mx_row, __shfl_xor_sync(kFullMask, mx_row, 1));
    mx_row = fmaxf(mx_row, __shfl_xor_sync(kFullMask, mx_row, 2));

    const float g_row = (mx_row > 1e-10f) ? ((kUe4m3MaxVal * kFp4MaxVal) / mx_row) : 0.0f;
    if (sub == 0) {
        *dst_ik = (mx_row > 1e-10f) ? (mx_row / (kUe4m3MaxVal * kFp4MaxVal)) : 0.0f;
    }

    #pragma unroll
    for (int c = 0; c < CHUNKS; ++c) {
        float mx_lo = 0.0f, mx_hi = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            v_lo[c][i] *= g_row;
            v_hi[c][i] *= g_row;
            mx_lo = fmaxf(mx_lo, fabsf(v_lo[c][i]));
            mx_hi = fmaxf(mx_hi, fabsf(v_hi[c][i]));
        }
        mx_lo = fmaxf(mx_lo, __shfl_xor_sync(kFullMask, mx_lo, 1));
        mx_hi = fmaxf(mx_hi, __shfl_xor_sync(kFullMask, mx_hi, 1));

        uint32_t s_lo = 0u, s_hi = 0u;
        float inv_lo = 0.0f, inv_hi = 0.0f;
        cvt_two_scales_ue4m3(mx_lo, mx_hi, s_lo, s_hi, inv_lo, inv_hi);
        *reinterpret_cast<uint32_t*>(dst_k + c * 32 + sub * 4)
            = pack_f8_e2m1(v_lo[c][0], v_lo[c][1], v_lo[c][2], v_lo[c][3],
                           v_lo[c][4], v_lo[c][5], v_lo[c][6], v_lo[c][7], inv_lo);
        *reinterpret_cast<uint32_t*>(dst_k + c * 32 + 16 + sub * 4)
            = pack_f8_e2m1(v_hi[c][0], v_hi[c][1], v_hi[c][2], v_hi[c][3],
                           v_hi[c][4], v_hi[c][5], v_hi[c][6], v_hi[c][7], inv_hi);
        const uint32_t sk_packed = pack_chunk64_scales(s_lo, s_hi);
        if (sub == 0) dst_sk[c] = sk_packed;
    }
}

// ----------------------------------------------------------------------------
// 4. Kernel 1B: Per-Channel V -> Pre-Permuted NVFP4 Vt4 + Contiguous Svt + Iv
// ----------------------------------------------------------------------------
template <int D>
__global__ void __launch_bounds__(256) quant_v_single_nvfp4_kernel(
    const bf16* __restrict__ V, uint8_t* __restrict__ Vt4,
    uint32_t* __restrict__ Svt, float* __restrict__ Iv,
    int len, int len_pad) {
    constexpr int C = 8 * D;
    const int c8    = blockIdx.x * 8;
    const int head  = blockIdx.y;
    const int batch = blockIdx.z;
    const int bh    = batch * 8 + head;
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;

    const bf16* Vb = V + size_t(batch) * len * C + head * D + c8;
    const bf162 z2 = __float2bfloat162_rn(0.0f);
    bf162 mx2[4] = {z2, z2, z2, z2};
    for (int t = tid; t < len; t += 256) {
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(Vb + size_t(t) * C));
        const auto* p2 = reinterpret_cast<const bf162*>(&v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) mx2[j] = __hmax2(mx2[j], __habs2(p2[j]));
    }

    float mx[8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(mx2[j]);
        mx[j * 2 + 0] = f.x;
        mx[j * 2 + 1] = f.y;
    }

    __shared__ float sMx[8][8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const unsigned u = __reduce_max_sync(kFullMask, __float_as_uint(mx[j]));
        if (lane == 0) sMx[j][warp] = __uint_as_float(u);
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float t = (lane < 8) ? sMx[j][lane] : 0.0f;
            const unsigned u = __reduce_max_sync(kFullMask, __float_as_uint(t));
            if (lane == 0) sMx[j][0] = __uint_as_float(u);
        }
    }
    __syncthreads();

    const float my_m = sMx[warp][0];
    const float my_g = (my_m > 1e-10f) ? ((kUe4m3MaxVal * kFp4MaxVal) / my_m) : 0.0f;
    if (tid < 8) {
        const float m = sMx[tid][0];
        Iv[size_t(bh) * D + c8 + tid] = (m > 1e-10f) ? (m / (kUe4m3MaxVal * kFp4MaxVal)) : 0.0f;
    }

    __shared__ __align__(16) bf16 sVal[2][8][256];
    const size_t bh_d0 = size_t(bh) * D + c8;
    const size_t vt_stride_b = size_t(len_pad >> 1);
    const size_t svt_chunks  = size_t(len_pad >> 6);
    const int slot = ((tid >> 6) << 6) | k_orig_to_mma64(tid & 63);
    const bf16 z1 = __float2bfloat16_rn(0.0f);

    for (int t0 = 0, stg = 0; t0 < len_pad; t0 += 256, stg ^= 1) {
        const int t = t0 + tid;
        if (t < len) {
            const uint4 v = __ldg(reinterpret_cast<const uint4*>(Vb + size_t(t) * C));
            const auto* pb = reinterpret_cast<const bf16*>(&v);
            #pragma unroll
            for (int j = 0; j < 8; ++j) sVal[stg][j][slot] = pb[j];
        } else {
            #pragma unroll
            for (int j = 0; j < 8; ++j) sVal[stg][j][slot] = z1;
        }
        __syncthreads();

        const uint4 vr = *reinterpret_cast<const uint4*>(&sVal[stg][warp][lane * 8]);
        const auto* pr2 = reinterpret_cast<const bf162*>(&vr);
        const float2 f0 = __bfloat1622float2(pr2[0]), f1 = __bfloat1622float2(pr2[1]);
        const float2 f2 = __bfloat1622float2(pr2[2]), f3 = __bfloat1622float2(pr2[3]);

        uint32_t q8 = 0u, s_u8 = 0u;
        quant_block16_pair(
            f0.x * my_g, f0.y * my_g, f1.x * my_g, f1.y * my_g,
            f2.x * my_g, f2.y * my_g, f3.x * my_g, f3.y * my_g,
            q8, s_u8);

        if (t0 + lane * 8 < len_pad) {
            uint8_t* dst = Vt4 + (bh_d0 + warp) * vt_stride_b + (t0 >> 1);
            reinterpret_cast<uint32_t*>(dst)[lane] = q8;
        }
        const uint32_t s1 = __shfl_down_sync(kFullMask, s_u8, 2);
        const uint32_t s2 = __shfl_down_sync(kFullMask, s_u8, 4);
        const uint32_t s3 = __shfl_down_sync(kFullMask, s_u8, 6);
        if ((lane & 7) == 0) {
            const size_t chunk_idx = size_t(t0 >> 6) + size_t(lane >> 3);
            if (chunk_idx < svt_chunks) {
                Svt[(size_t(bh) * svt_chunks + chunk_idx) * D + c8 + warp]
                    = s_u8 | (s1 << 8) | (s2 << 16) | (s3 << 24);
            }
        }
    }
}

template <int D>
__global__ void __launch_bounds__(256) quant_v_max_nvfp4_kernel(
    const bf16* __restrict__ V, uint32_t* __restrict__ Iv_max, int len) {
    constexpr int C = 8 * D;
    const int c8    = blockIdx.x * 8;
    const int t0    = blockIdx.y * 256;
    const int bh    = blockIdx.z;
    const int batch = bh >> 3;
    const int head  = bh & 7;
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;

    const int t = t0 + tid;
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
    if (t < len) {
        const bf16* Vb = V + (size_t(batch) * len + t) * C + head * D + c8;
        v = __ldg(reinterpret_cast<const uint4*>(Vb));
    }
    const auto* p2 = reinterpret_cast<const bf162*>(&v);

    __shared__ uint32_t sMx[8][8];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(__habs2(p2[j]));
        const uint32_t u0 = __reduce_max_sync(kFullMask, __float_as_uint(f.x));
        const uint32_t u1 = __reduce_max_sync(kFullMask, __float_as_uint(f.y));
        if (lane == 0) {
            sMx[j * 2 + 0][warp] = u0;
            sMx[j * 2 + 1][warp] = u1;
        }
    }
    __syncthreads();
    if (warp == 0) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t val = (lane < 8) ? sMx[j][lane] : 0u;
            const uint32_t res = __reduce_max_sync(kFullMask, val);
            if (lane == 0) atomicMax(&Iv_max[size_t(bh) * D + c8 + j], res);
        }
    }
}

template <int D>
__global__ void __launch_bounds__(256) quant_v_pack_nvfp4_kernel(
    const bf16* __restrict__ V, const uint32_t* __restrict__ Iv_max,
    uint8_t* __restrict__ Vt4, uint32_t* __restrict__ Svt, float* __restrict__ Iv,
    int len, int len_pad) {
    constexpr int C = 8 * D;
    const int c8    = blockIdx.x * 8;
    const int t0    = blockIdx.y * 256;
    const int bh    = blockIdx.z;
    const int batch = bh >> 3;
    const int head  = bh & 7;
    const int tid   = threadIdx.x;
    const int lane  = tid & 31;
    const int warp  = tid >> 5;

    const float my_m = __uint_as_float(__ldg(&Iv_max[size_t(bh) * D + c8 + warp]));
    const float my_g = (my_m > 1e-10f) ? ((kUe4m3MaxVal * kFp4MaxVal) / my_m) : 0.0f;
    if (blockIdx.y == 0 && tid < 8) {
        const float m = __uint_as_float(__ldg(&Iv_max[size_t(bh) * D + c8 + tid]));
        Iv[size_t(bh) * D + c8 + tid] = (m > 1e-10f) ? (m / (kUe4m3MaxVal * kFp4MaxVal)) : 0.0f;
    }

    __shared__ __align__(16) bf16 sVal[8][256];
    const int slot = ((tid >> 6) << 6) | k_orig_to_mma64(tid & 63);
    const int t = t0 + tid;
    if (t < len) {
        const bf16* Vb = V + (size_t(batch) * len + t) * C + head * D + c8;
        const uint4 v = __ldg(reinterpret_cast<const uint4*>(Vb));
        const auto* pb = reinterpret_cast<const bf16*>(&v);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sVal[j][slot] = pb[j];
    } else {
        const bf16 z1 = __float2bfloat16_rn(0.0f);
        #pragma unroll
        for (int j = 0; j < 8; ++j) sVal[j][slot] = z1;
    }
    __syncthreads();

    const uint4 vr = *reinterpret_cast<const uint4*>(&sVal[warp][lane * 8]);
    const auto* pr2 = reinterpret_cast<const bf162*>(&vr);
    const float2 f0 = __bfloat1622float2(pr2[0]), f1 = __bfloat1622float2(pr2[1]);
    const float2 f2 = __bfloat1622float2(pr2[2]), f3 = __bfloat1622float2(pr2[3]);

    uint32_t q8 = 0u, s_u8 = 0u;
    quant_block16_pair(
        f0.x * my_g, f0.y * my_g, f1.x * my_g, f1.y * my_g,
        f2.x * my_g, f2.y * my_g, f3.x * my_g, f3.y * my_g,
        q8, s_u8);

    const size_t vt_stride_b = size_t(len_pad >> 1);
    const size_t svt_chunks  = size_t(len_pad >> 6);
    uint8_t* dst = Vt4 + (size_t(bh) * D + c8 + warp) * vt_stride_b + (t0 >> 1);
    reinterpret_cast<uint32_t*>(dst)[lane] = q8;

    const uint32_t s1 = __shfl_down_sync(kFullMask, s_u8, 2);
    const uint32_t s2 = __shfl_down_sync(kFullMask, s_u8, 4);
    const uint32_t s3 = __shfl_down_sync(kFullMask, s_u8, 6);
    if ((lane & 7) == 0) {
        const size_t chunk_idx = size_t(t0 >> 6) + size_t(lane >> 3);
        Svt[(size_t(bh) * svt_chunks + chunk_idx) * D + c8 + warp]
            = s_u8 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// ----------------------------------------------------------------------------
// 5. Kernel 2: V10 NVFP4 Self-Attention (SpargeAttn Stage-1 + Stage-2 + FA4)
// ----------------------------------------------------------------------------
template <int D, int D_PAD, int BM, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, 2) self_attn_nvfp4_kernel(
    const bf16* __restrict__ q_bf16,
    const uint8_t* __restrict__ k4, const uint32_t* __restrict__ sk,
    const uint8_t* __restrict__ vt4, const uint32_t* __restrict__ svt,
    const float* __restrict__ ksc, const float* __restrict__ vsc,
    const uint64_t* __restrict__ tile_mask, // nullptr -> dense
    bf16* __restrict__ y, int n) {
    constexpr int T         = 64;
    constexpr int C         = 8 * D;
    constexpr int THREADS   = WARPS * 32;
    constexpr int CHUNKS_Q  = D_PAD / 64;
    constexpr int K_BYTES   = D_PAD / 2;
    constexpr int K_STRIDE  = K_BYTES + 16;
    constexpr int VT_BYTES  = T / 2;
    constexpr int VT_STRIDE = VT_BYTES + 16;
    constexpr int N_TILES   = 8;
    constexpr int D_TILES   = D / 8;

    struct alignas(16) Stage {
        uint8_t  k[T][K_STRIDE];
        uint32_t sk[T][CHUNKS_Q];
        float    ik[T];
        uint8_t  vt[D][VT_STRIDE];
        uint32_t svt[D];
    };
    __shared__ Stage sm[2];
    __shared__ int sActiveTiles[64];
    __shared__ int sNumActive;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int quad  = lane >> 2;
    const int sub   = lane & 3;
    const int head  = blockIdx.y;
    const int batch = blockIdx.z;
    const int bh    = batch * 8 + head;
    const int num_tiles = n >> 6;
    const int num_q_blks = n / BM;

    // Build compact list of active K-tiles from SpargeAttn Stage-1 bitmask
    if (tid == 0) {
        if (tile_mask && num_tiles <= 64) {
            uint64_t m = tile_mask[size_t(bh) * num_q_blks + blockIdx.x];
            int cnt = 0;
            while (m) {
                const int tz = __ffsll(static_cast<long long>(m)) - 1;
                sActiveTiles[cnt++] = tz;
                m &= (m - 1ULL);
            }
            sNumActive = cnt;
        } else {
            for (int i = 0; i < num_tiles; ++i) sActiveTiles[i] = i;
            sNumActive = num_tiles;
        }
    }
    __syncthreads();
    const int num_active = sNumActive;

    const uint8_t*  kb   = k4  + size_t(bh) * n * K_BYTES;
    const uint32_t* skb  = sk  + size_t(bh) * n * CHUNKS_Q;
    const float*    ikb  = ksc + size_t(bh) * n;
    const uint8_t*  vtb  = vt4 + size_t(bh) * D * (n >> 1);
    const uint32_t* svtb = svt + size_t(bh) * num_tiles * D;
    const float*    ivb  = vsc + size_t(bh) * D;

    auto stage_kv = [&](Stage& dst, int tile_idx) {
        const int pos = tile_idx * T;
        constexpr int K_U4    = K_BYTES / 16;
        constexpr int VT_U4   = VT_BYTES / 16;
        constexpr int SK_16B  = (T * CHUNKS_Q * 4) / 16;
        constexpr int SVT_16B = (D * 4) / 16;

        const uint8_t* ks = kb + size_t(pos) * K_BYTES;
        #pragma unroll
        for (int idx = tid; idx < T * K_U4; idx += THREADS) {
            const int r   = idx / K_U4;
            const int c16 = (idx - r * K_U4) * 16;
            cp_async_16b(&dst.k[r][c16], ks + size_t(r) * K_BYTES + c16);
        }
        const uint8_t* sk_bytes = reinterpret_cast<const uint8_t*>(skb + size_t(pos) * CHUNKS_Q);
        #pragma unroll
        for (int idx = tid; idx < SK_16B; idx += THREADS) {
            cp_async_16b(reinterpret_cast<uint8_t*>(dst.sk) + idx * 16, sk_bytes + idx * 16);
        }
        if (tid < (T / 4)) {
            cp_async_16b(dst.ik + tid * 4, ikb + pos + tid * 4);
        }
        #pragma unroll
        for (int idx = tid; idx < D * VT_U4; idx += THREADS) {
            const int d   = idx / VT_U4;
            const int c16 = (idx - d * VT_U4) * 16;
            cp_async_16b(&dst.vt[d][c16], vtb + size_t(d) * (n >> 1) + (pos >> 1) + c16);
        }
        if (tid < SVT_16B) {
            cp_async_16b(reinterpret_cast<uint8_t*>(dst.svt) + tid * 16,
                         reinterpret_cast<const uint8_t*>(svtb + size_t(tile_idx) * D) + tid * 16);
        }
        cp_async_commit();
    };

    stage_kv(sm[0], sActiveTiles[0]);

    uint32_t q_lo0[CHUNKS_Q], q_hi0[CHUNKS_Q], sq0[CHUNKS_Q];
    uint32_t q_lo1[CHUNKS_Q], q_hi1[CHUNKS_Q], sq1[CHUNKS_Q];
    float iq0 = 0.0f, iq1 = 0.0f;
    {
        const int row = blockIdx.x * BM + warp * 16 + quad;
        const bf16* q_head = q_bf16 + (size_t(batch) * n + row) * C + head * D;
        load_quant_q_row_nvfp4<D, CHUNKS_Q>(q_head,         sub, q_lo0, q_hi0, sq0, iq0);
        load_quant_q_row_nvfp4<D, CHUNKS_Q>(q_head + 8 * C, sub, q_lo1, q_hi1, sq1, iq1);
    }
    uint4 q_frag[CHUNKS_Q];
    uint32_t sq_frag[CHUNKS_Q];
    #pragma unroll
    for (int c = 0; c < CHUNKS_Q; ++c) {
        q_frag[c]  = make_uint4(q_lo0[c], q_lo1[c], q_hi0[c], q_hi1[c]);
        sq_frag[c] = (sub & 1) ? sq1[c] : sq0[c];
    }

    float prev0 = -INFINITY, prev1 = -INFINITY;
    float den0 = 0.0f, den1 = 0.0f;
    float o[D_TILES][4] = {};
    const int matrixRow = (lane & 7) + ((lane >> 4) * 8);
    const int matrixCol = (lane & 8) * 2;

    for (int idx = 0; idx < num_active; ++idx) {
        cp_async_wait<0>();
        __syncthreads();
        if (idx + 1 < num_active) stage_kv(sm[(idx + 1) & 1], sActiveTiles[idx + 1]);
        const Stage& cur = sm[idx & 1];

        float s[N_TILES][4];
        float m0 = -INFINITY, m1 = -INFINITY;
        #pragma unroll
        for (int j = 0; j < N_TILES; j += 2) {
            s[j][0] = s[j][1] = s[j][2] = s[j][3] = 0.0f;
            s[j + 1][0] = s[j + 1][1] = s[j + 1][2] = s[j + 1][3] = 0.0f;
            #pragma unroll
            for (int c = 0; c < CHUNKS_Q; ++c) {
                const uint4 kb4 = ldmatrix_x4(&cur.k[j * 8 + matrixRow][c * 32 + matrixCol]);
                const uint32_t sk_a = cur.sk[j * 8 + quad][c];
                const uint32_t sk_b = cur.sk[(j + 1) * 8 + quad][c];
                mma_nvfp4_m16n8k64(s[j],     q_frag[c], make_uint2(kb4.x, kb4.y), sq_frag[c], 0, 0, sk_a, 0, 0);
                mma_nvfp4_m16n8k64(s[j + 1], q_frag[c], make_uint2(kb4.z, kb4.w), sq_frag[c], 0, 0, sk_b, 0, 0);
            }
            #pragma unroll
            for (int i = j; i < j + 2; ++i) {
                const float2 kv = *reinterpret_cast<const float2*>(&cur.ik[i * 8 + 2 * sub]);
                s[i][0] *= kv.x; s[i][1] *= kv.y;
                s[i][2] *= kv.x; s[i][3] *= kv.y;
                m0 = fmaxf(m0, fmaxf(s[i][0], s[i][1]));
                m1 = fmaxf(m1, fmaxf(s[i][2], s[i][3]));
            }
        }
        m0 *= iq0;
        m1 *= iq1;
        m0 = fmaxf(m0, __shfl_xor_sync(kFullMask, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(kFullMask, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(kFullMask, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(kFullMask, m1, 2));

        // SpargeAttn Stage-2: Warp-Uniform Online-Softmax PV-Skip
        if (idx > 0 && __all_sync(kFullMask, (m0 < prev0 - kPvSkipTau) && (m1 < prev1 - kPvSkipTau))) {
            continue;
        }

        // FlashAttention-4 Deferred Softmax Rescaling (100% Exact Math)
        if (idx == 0) {
            prev0 = m0;
            prev1 = m1;
        } else {
            const bool need_r0 = (m0 > prev0 + kRescaleThreshold);
            const bool need_r1 = (m1 > prev1 + kRescaleThreshold);
            if (__any_sync(kFullMask, need_r0 || need_r1)) {
                const float new_m0 = need_r0 ? m0 : prev0;
                const float new_m1 = need_r1 ? m1 : prev1;
                const float a0     = need_r0 ? exp2f(prev0 - new_m0) : 1.0f;
                const float a1     = need_r1 ? exp2f(prev1 - new_m1) : 1.0f;
                prev0 = new_m0;
                prev1 = new_m1;
                den0 *= a0;
                den1 *= a1;
                #pragma unroll
                for (int d = 0; d < D_TILES; ++d) {
                    o[d][0] *= a0; o[d][1] *= a0;
                    o[d][2] *= a1; o[d][3] *= a1;
                }
            }
        }

        const float shift0 = prev0 - kLog2_Deferred;
        const float shift1 = prev1 - kLog2_Deferred;
        float sum0 = 0.0f, sum1 = 0.0f;

        #pragma unroll
        for (int u = 0; u < 8; ++u) {
            const float x0 = __fmaf_rn(s[u][0], iq0, -shift0);
            const float x1 = __fmaf_rn(s[u][1], iq0, -shift0);
            const float x2 = __fmaf_rn(s[u][2], iq1, -shift1);
            const float x3 = __fmaf_rn(s[u][3], iq1, -shift1);
            if (u & 1) {
                s[u][0] = exp2_deg2_fma(x0); s[u][1] = exp2_deg2_fma(x1);
                s[u][2] = exp2_deg2_fma(x2); s[u][3] = exp2_deg2_fma(x3);
            } else {
                s[u][0] = exp2f(x0); s[u][1] = exp2f(x1);
                s[u][2] = exp2f(x2); s[u][3] = exp2f(x3);
            }
            sum0 += s[u][0] + s[u][1];
            sum1 += s[u][2] + s[u][3];
        }

        uint4 p_frag;
        uint32_t sp;
        pack_p64_nvfp4_fast(s, sub, p_frag, sp);

        #pragma unroll
        for (int d = 0; d + 1 < D_TILES; d += 2) {
            const uint4 v4 = ldmatrix_x4(&cur.vt[d * 8 + matrixRow][matrixCol]);
            const uint32_t sv0 = cur.svt[d * 8 + quad];
            const uint32_t sv1 = cur.svt[(d + 1) * 8 + quad];
            mma_nvfp4_m16n8k64(o[d],     p_frag, make_uint2(v4.x, v4.y), sp, 0, 0, sv0, 0, 0);
            mma_nvfp4_m16n8k64(o[d + 1], p_frag, make_uint2(v4.z, v4.w), sp, 0, 0, sv1, 0, 0);
        }
        if constexpr ((D_TILES & 1) != 0) {
            const int d = D_TILES - 1;
            const uint2 v2 = ldmatrix_x2(&cur.vt[d * 8 + (lane & 7)][((lane >> 3) & 1) * 16]);
            const uint32_t sv = cur.svt[d * 8 + quad];
            mma_nvfp4_m16n8k64(o[d], p_frag, v2, sp, 0, 0, sv, 0, 0);
        }

        sum0 += __shfl_xor_sync(kFullMask, sum0, 1);
        sum0 += __shfl_xor_sync(kFullMask, sum0, 2);
        sum1 += __shfl_xor_sync(kFullMask, sum1, 1);
        sum1 += __shfl_xor_sync(kFullMask, sum1, 2);
        den0 += sum0;
        den1 += sum1;
    }

    const int row = blockIdx.x * BM + warp * 16 + quad;
    const float inv0 = 1.0f / fmaxf(den0, 1e-30f);
    const float inv1 = 1.0f / fmaxf(den1, 1e-30f);
    bf16* out = y + (size_t(batch) * n + row) * C + head * D;
    #pragma unroll
    for (int d = 0; d < D_TILES; ++d) {
        const int c = d * 8 + sub * 2;
        const float2 sv = *reinterpret_cast<const float2*>(&ivb[c]);
        *reinterpret_cast<uint32_t*>(out + c)         = pack_f2_bf16x2(o[d][0] * (sv.x * inv0), o[d][1] * (sv.y * inv0));
        *reinterpret_cast<uint32_t*>(out + 8 * C + c) = pack_f2_bf16x2(o[d][2] * (sv.x * inv1), o[d][3] * (sv.y * inv1));
    }
}

// ----------------------------------------------------------------------------
// 6. Kernel 3: Single-Tile NVFP4 Cross-Attention for 77 CLIP Tokens (D=40/80/160)
// ----------------------------------------------------------------------------
template <int D, int D_PAD, int BM, int WARPS>
__global__ void __launch_bounds__(WARPS * 32, 2) cross_attn_77_nvfp4_kernel(
    const bf16* __restrict__ q_bf16,
    const uint8_t* __restrict__ k4, const uint32_t* __restrict__ sk,
    const uint8_t* __restrict__ vt4, const uint32_t* __restrict__ svt,
    const float* __restrict__ ksc, const float* __restrict__ vsc,
    bf16* __restrict__ y, int len_q, int kv_batch_off) {
    constexpr int C         = 8 * D;
    constexpr int THREADS   = WARPS * 32;
    constexpr int CHUNKS_Q  = D_PAD / 64;
    constexpr int K_BYTES   = D_PAD / 2;
    constexpr int K_STRIDE  = K_BYTES + 16;
    constexpr int LK_PAD    = 128;
    constexpr int T_Q       = 80;
    constexpr int VT_BYTES  = 64;
    constexpr int VT_STRIDE = 80;
    constexpr int D_TILES   = D / 8;
    constexpr int LEN_K     = 77;

    struct alignas(16) SharedKV {
        uint8_t  k[T_Q][K_STRIDE];
        uint32_t sk[T_Q][CHUNKS_Q];
        float    ik[T_Q];
        uint8_t  vt[D][VT_STRIDE];
        uint32_t svt[2][D];
    };
    __shared__ SharedKV sm;

    const int tid   = threadIdx.x;
    const int warp  = tid >> 5;
    const int lane  = tid & 31;
    const int quad  = lane >> 2;
    const int sub   = lane & 3;
    const int head  = blockIdx.y;
    const int batch = blockIdx.z;
    const int bh_kv = (batch + kv_batch_off) * 8 + head;

    const uint8_t*  kb   = k4  + size_t(bh_kv) * LK_PAD * K_BYTES;
    const uint32_t* skb  = sk  + size_t(bh_kv) * LK_PAD * CHUNKS_Q;
    const float*    ikb  = ksc + size_t(bh_kv) * LK_PAD;
    const uint8_t*  vtb  = vt4 + size_t(bh_kv) * D * VT_BYTES;
    const uint32_t* svtb = svt + size_t(bh_kv) * 2 * D;
    const float*    ivb  = vsc + size_t(bh_kv) * D;

    constexpr int K_U4    = K_BYTES / 16;
    constexpr int VT_U4   = VT_BYTES / 16;
    constexpr int SK_16B  = (T_Q * CHUNKS_Q * 4) / 16;
    constexpr int SVT_16B = (2 * D * 4) / 16;

    #pragma unroll
    for (int idx = tid; idx < T_Q * K_U4; idx += THREADS) {
        const int r   = idx / K_U4;
        const int c16 = (idx - r * K_U4) * 16;
        cp_async_16b(&sm.k[r][c16], kb + size_t(r) * K_BYTES + c16);
    }
    #pragma unroll
    for (int idx = tid; idx < SK_16B; idx += THREADS) {
        cp_async_16b(reinterpret_cast<uint8_t*>(sm.sk) + idx * 16,
                     reinterpret_cast<const uint8_t*>(skb) + idx * 16);
    }
    if (tid < (T_Q / 4)) {
        cp_async_16b(sm.ik + tid * 4, ikb + tid * 4);
    }
    #pragma unroll
    for (int idx = tid; idx < D * VT_U4; idx += THREADS) {
        const int d   = idx / VT_U4;
        const int c16 = (idx - d * VT_U4) * 16;
        cp_async_16b(&sm.vt[d][c16], vtb + size_t(d) * VT_BYTES + c16);
    }
    if (tid < SVT_16B) {
        cp_async_16b(reinterpret_cast<uint8_t*>(sm.svt) + tid * 16,
                     reinterpret_cast<const uint8_t*>(svtb) + tid * 16);
    }
    cp_async_commit();

    const int gr0 = blockIdx.x * BM + warp * 16 + quad;
    const int gr1 = gr0 + 8;
    const bf16* q_base = q_bf16 + size_t(batch) * len_q * C + head * D;
    uint32_t q_lo0[CHUNKS_Q]{}, q_hi0[CHUNKS_Q]{}, sq0[CHUNKS_Q]{};
    uint32_t q_lo1[CHUNKS_Q]{}, q_hi1[CHUNKS_Q]{}, sq1[CHUNKS_Q]{};
    float iq0 = 0.0f, iq1 = 0.0f;
    if (gr0 < len_q) load_quant_q_row_nvfp4<D, CHUNKS_Q>(q_base + size_t(gr0) * C, sub, q_lo0, q_hi0, sq0, iq0);
    if (gr1 < len_q) load_quant_q_row_nvfp4<D, CHUNKS_Q>(q_base + size_t(gr1) * C, sub, q_lo1, q_hi1, sq1, iq1);

    uint4 q_frag[CHUNKS_Q];
    uint32_t sq_frag[CHUNKS_Q];
    #pragma unroll
    for (int c = 0; c < CHUNKS_Q; ++c) {
        q_frag[c]  = make_uint4(q_lo0[c], q_lo1[c], q_hi0[c], q_hi1[c]);
        sq_frag[c] = (sub & 1) ? sq1[c] : sq0[c];
    }

    cp_async_wait<0>();
    __syncthreads();

    const int matrixRow = (lane & 7) + ((lane >> 4) * 8);
    const int matrixCol = (lane & 8) * 2;
    float s_main[8][4];
    float s_tail[2][4];
    float m0 = -INFINITY, m1 = -INFINITY;

    #pragma unroll
    for (int j = 0; j < 8; j += 2) {
        s_main[j][0] = s_main[j][1] = s_main[j][2] = s_main[j][3] = 0.0f;
        s_main[j + 1][0] = s_main[j + 1][1] = s_main[j + 1][2] = s_main[j + 1][3] = 0.0f;
        #pragma unroll
        for (int c = 0; c < CHUNKS_Q; ++c) {
            const uint4 kb4 = ldmatrix_x4(&sm.k[j * 8 + matrixRow][c * 32 + matrixCol]);
            const uint32_t sk_a = sm.sk[j * 8 + quad][c];
            const uint32_t sk_b = sm.sk[(j + 1) * 8 + quad][c];
            mma_nvfp4_m16n8k64(s_main[j],     q_frag[c], make_uint2(kb4.x, kb4.y), sq_frag[c], 0, 0, sk_a, 0, 0);
            mma_nvfp4_m16n8k64(s_main[j + 1], q_frag[c], make_uint2(kb4.z, kb4.w), sq_frag[c], 0, 0, sk_b, 0, 0);
        }
        #pragma unroll
        for (int i = j; i < j + 2; ++i) {
            const float2 kv = *reinterpret_cast<const float2*>(&sm.ik[i * 8 + 2 * sub]);
            s_main[i][0] *= iq0 * kv.x; s_main[i][1] *= iq0 * kv.y;
            s_main[i][2] *= iq1 * kv.x; s_main[i][3] *= iq1 * kv.y;
            m0 = fmaxf(m0, fmaxf(s_main[i][0], s_main[i][1]));
            m1 = fmaxf(m1, fmaxf(s_main[i][2], s_main[i][3]));
        }
    }
    {
        s_tail[0][0] = s_tail[0][1] = s_tail[0][2] = s_tail[0][3] = 0.0f;
        s_tail[1][0] = s_tail[1][1] = s_tail[1][2] = s_tail[1][3] = 0.0f;
        #pragma unroll
        for (int c = 0; c < CHUNKS_Q; ++c) {
            const uint4 kb4 = ldmatrix_x4(&sm.k[64 + matrixRow][c * 32 + matrixCol]);
            const uint32_t sk_a = sm.sk[64 + quad][c];
            const uint32_t sk_b = sm.sk[72 + quad][c];
            mma_nvfp4_m16n8k64(s_tail[0], q_frag[c], make_uint2(kb4.x, kb4.y), sq_frag[c], 0, 0, sk_a, 0, 0);
            mma_nvfp4_m16n8k64(s_tail[1], q_frag[c], make_uint2(kb4.z, kb4.w), sq_frag[c], 0, 0, sk_b, 0, 0);
        }
        const float2 kv8 = *reinterpret_cast<const float2*>(&sm.ik[64 + 2 * sub]);
        s_tail[0][0] *= iq0 * kv8.x; s_tail[0][1] *= iq0 * kv8.y;
        s_tail[0][2] *= iq1 * kv8.x; s_tail[0][3] *= iq1 * kv8.y;

        const int col9 = 72 + 2 * sub;
        const float2 kv9 = *reinterpret_cast<const float2*>(&sm.ik[col9]);
        s_tail[1][0] = (col9 < LEN_K)     ? (s_tail[1][0] * iq0 * kv9.x) : -INFINITY;
        s_tail[1][1] = (col9 + 1 < LEN_K) ? (s_tail[1][1] * iq0 * kv9.y) : -INFINITY;
        s_tail[1][2] = (col9 < LEN_K)     ? (s_tail[1][2] * iq1 * kv9.x) : -INFINITY;
        s_tail[1][3] = (col9 + 1 < LEN_K) ? (s_tail[1][3] * iq1 * kv9.y) : -INFINITY;

        m0 = fmaxf(m0, fmaxf(fmaxf(s_tail[0][0], s_tail[0][1]), fmaxf(s_tail[1][0], s_tail[1][1])));
        m1 = fmaxf(m1, fmaxf(fmaxf(s_tail[0][2], s_tail[0][3]), fmaxf(s_tail[1][2], s_tail[1][3])));
    }

    m0 = fmaxf(m0, __shfl_xor_sync(kFullMask, m0, 1));
    m0 = fmaxf(m0, __shfl_xor_sync(kFullMask, m0, 2));
    m1 = fmaxf(m1, __shfl_xor_sync(kFullMask, m1, 1));
    m1 = fmaxf(m1, __shfl_xor_sync(kFullMask, m1, 2));

    const float shift0 = m0 - kLog2_448x6;
    const float shift1 = m1 - kLog2_448x6;
    float sum0 = 0.0f, sum1 = 0.0f;
    float o[D_TILES][4] = {};

    {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            s_main[i][0] = exp2f(s_main[i][0] - shift0); s_main[i][1] = exp2f(s_main[i][1] - shift0);
            s_main[i][2] = exp2f(s_main[i][2] - shift1); s_main[i][3] = exp2f(s_main[i][3] - shift1);
            sum0 += s_main[i][0] + s_main[i][1];
            sum1 += s_main[i][2] + s_main[i][3];
        }
        uint4 p_frag;
        uint32_t sp;
        pack_p64_nvfp4_fast(s_main, sub, p_frag, sp);

        #pragma unroll
        for (int d = 0; d + 1 < D_TILES; d += 2) {
            const uint4 v4 = ldmatrix_x4(&sm.vt[d * 8 + matrixRow][matrixCol]);
            mma_nvfp4_m16n8k64(o[d],     p_frag, make_uint2(v4.x, v4.y), sp, 0, 0, sm.svt[0][d * 8 + quad],       0, 0);
            mma_nvfp4_m16n8k64(o[d + 1], p_frag, make_uint2(v4.z, v4.w), sp, 0, 0, sm.svt[0][(d + 1) * 8 + quad], 0, 0);
        }
        if constexpr ((D_TILES & 1) != 0) {
            const int d = D_TILES - 1;
            const uint2 v2 = ldmatrix_x2(&sm.vt[d * 8 + (lane & 7)][((lane >> 3) & 1) * 16]);
            mma_nvfp4_m16n8k64(o[d], p_frag, v2, sp, 0, 0, sm.svt[0][d * 8 + quad], 0, 0);
        }
    }

    {
        s_tail[0][0] = exp2f(s_tail[0][0] - shift0); s_tail[0][1] = exp2f(s_tail[0][1] - shift0);
        s_tail[0][2] = exp2f(s_tail[0][2] - shift1); s_tail[0][3] = exp2f(s_tail[0][3] - shift1);
        s_tail[1][0] = exp2f(s_tail[1][0] - shift0); s_tail[1][1] = exp2f(s_tail[1][1] - shift0);
        s_tail[1][2] = exp2f(s_tail[1][2] - shift1); s_tail[1][3] = exp2f(s_tail[1][3] - shift1);
        sum0 += s_tail[0][0] + s_tail[0][1] + s_tail[1][0] + s_tail[1][1];
        sum1 += s_tail[0][2] + s_tail[0][3] + s_tail[1][2] + s_tail[1][3];

        uint4 p_frag;
        uint32_t sp;
        pack_p16_tail_nvfp4_fast(s_tail[0], s_tail[1], sub, p_frag, sp);

        #pragma unroll
        for (int d = 0; d + 1 < D_TILES; d += 2) {
            const uint2 v2 = ldmatrix_x2(&sm.vt[d * 8 + (lane & 15)][32]);
            mma_nvfp4_m16n8k64(o[d],     p_frag, make_uint2(v2.x, 0u), sp, 0, 0, sm.svt[1][d * 8 + quad],       0, 0);
            mma_nvfp4_m16n8k64(o[d + 1], p_frag, make_uint2(v2.y, 0u), sp, 0, 0, sm.svt[1][(d + 1) * 8 + quad], 0, 0);
        }
        if constexpr ((D_TILES & 1) != 0) {
            const int d = D_TILES - 1;
            const uint2 v2 = ldmatrix_x2(&sm.vt[d * 8 + (lane & 7)][32]);
            mma_nvfp4_m16n8k64(o[d], p_frag, make_uint2(v2.x, 0u), sp, 0, 0, sm.svt[1][d * 8 + quad], 0, 0);
        }
    }

    sum0 += __shfl_xor_sync(kFullMask, sum0, 1);
    sum0 += __shfl_xor_sync(kFullMask, sum0, 2);
    sum1 += __shfl_xor_sync(kFullMask, sum1, 1);
    sum1 += __shfl_xor_sync(kFullMask, sum1, 2);

    const float inv0 = 1.0f / fmaxf(sum0, 1e-30f);
    const float inv1 = 1.0f / fmaxf(sum1, 1e-30f);
    bf16* out = y + size_t(batch) * len_q * C + head * D;
    #pragma unroll
    for (int d = 0; d < D_TILES; ++d) {
        const int c = d * 8 + sub * 2;
        const float2 sv = *reinterpret_cast<const float2*>(&ivb[c]);
        if (gr0 < len_q)
            *reinterpret_cast<uint32_t*>(out + size_t(gr0) * C + c)
                = pack_f2_bf16x2(o[d][0] * (sv.x * inv0), o[d][1] * (sv.y * inv0));
        if (gr1 < len_q)
            *reinterpret_cast<uint32_t*>(out + size_t(gr1) * C + c)
                = pack_f2_bf16x2(o[d][2] * (sv.x * inv1), o[d][3] * (sv.y * inv1));
    }
}

template <int D, int D_PAD, int BM, int WARPS>
static void dispatch_self(const bf16* q, const bf16* k, const bf16* v, bf16* out,
                          int batch, int len, cudaStream_t stream) {
    if (len <= 0 || (len % BM) != 0 || (len % 64) != 0)
        throw std::invalid_argument("[HyperSM120] Self-attn sequence length must be a multiple of tile size");
    g_nv4_scratch.ensure(batch, len, D, D_PAD);

    quant_k_nvfp4_kernel<D, D_PAD><<<dim3((len + 63) / 64, 8, batch), 256, 0, stream>>>(
        k, g_nv4_scratch.k4, g_nv4_scratch.sk, g_nv4_scratch.ik, len, len);

    if (len >= 1024 && (len % 256) == 0) {
        cudaMemsetAsync(g_nv4_scratch.iv_max, 0, size_t(batch) * 8 * D * sizeof(uint32_t), stream);
        const dim3 vgrid(D / 8, len / 256, batch * 8);
        quant_v_max_nvfp4_kernel<D><<<vgrid, 256, 0, stream>>>(v, g_nv4_scratch.iv_max, len);
        quant_v_pack_nvfp4_kernel<D><<<vgrid, 256, 0, stream>>>(
            v, g_nv4_scratch.iv_max, g_nv4_scratch.vt4, g_nv4_scratch.svt, g_nv4_scratch.iv, len, len);
    } else {
        quant_v_single_nvfp4_kernel<D><<<dim3(D / 8, 8, batch), 256, 0, stream>>>(
            v, g_nv4_scratch.vt4, g_nv4_scratch.svt, g_nv4_scratch.iv, len, len);
    }

    const uint64_t* mask_ptr = nullptr;
    const bool use_stage1 = (env_int("HYPER_SPARGE_S1", 1) != 0) && (len >= 1024) && (len <= 4096) && (BM == 128);
    if (use_stage1) {
        const int nq = len / 128;
        const int nk = len / 64;
        const float tau_log2 = env_float("HYPER_SPARGE_TAU", 6.0f);
        const float sim_gate = env_float("HYPER_SPARGE_SIM", 0.55f);
        sparge_pool_block_kernel<D, 128><<<dim3(nq, 8, batch), 128, 0, stream>>>(
            q, g_nv4_scratch.q_pool, g_nv4_scratch.q_sim, len);
        sparge_pool_block_kernel<D, 64><<<dim3(nk, 8, batch), 128, 0, stream>>>(
            k, g_nv4_scratch.k_pool, g_nv4_scratch.k_sim, len);
        sparge_build_mask_kernel<D><<<dim3(8, batch), 256, 0, stream>>>(
            g_nv4_scratch.q_pool, g_nv4_scratch.k_pool,
            g_nv4_scratch.q_sim, g_nv4_scratch.k_sim,
            g_nv4_scratch.tile_mask, nq, nk, tau_log2, sim_gate);
        mask_ptr = g_nv4_scratch.tile_mask;
    }

    self_attn_nvfp4_kernel<D, D_PAD, BM, WARPS><<<dim3(len / BM, 8, batch), WARPS * 32, 0, stream>>>(
        q, g_nv4_scratch.k4, g_nv4_scratch.sk, g_nv4_scratch.vt4, g_nv4_scratch.svt,
        g_nv4_scratch.ik, g_nv4_scratch.iv, mask_ptr, out, len);
}

} // namespace attn_nv4

// ----------------------------------------------------------------------------
// 7. Public Entry Points
// ----------------------------------------------------------------------------
void hyper_self_attn_nvfp4(const bf16* q, const bf16* k, const bf16* v, bf16* out,
                           int batch, int len, int head_dim, cudaStream_t stream) {
    if (head_dim == 40) {
        attn_nv4::dispatch_self<40, 64, 128, 8>(q, k, v, out, batch, len, stream);
    } else if (head_dim == 80) {
        attn_nv4::dispatch_self<80, 128, 128, 8>(q, k, v, out, batch, len, stream);
    } else if (head_dim == 160) {
        attn_nv4::dispatch_self<160, 192, 64, 4>(q, k, v, out, batch, len, stream);
    } else {
        throw std::invalid_argument("[HyperSM120] Unsupported SD1.5 head_dim in hyper_self_attn_nvfp4");
    }
}

void hyper_quant_cross_kv_nvfp4(int layer_idx, const bf16* k, const bf16* v,
                                int batch_ctx, int head_dim, cudaStream_t stream) {
    auto& slot = attn_nv4::g_cross_nv4[layer_idx];
    constexpr int lk_pad = 128;
    if (head_dim == 40) {
        slot.ensure(40, 64);
        attn_nv4::quant_k_nvfp4_kernel<40, 64><<<dim3(2, 8, batch_ctx), 256, 0, stream>>>(
            k, slot.k4, slot.sk, slot.ik, 77, lk_pad);
        attn_nv4::quant_v_single_nvfp4_kernel<40><<<dim3(5, 8, batch_ctx), 256, 0, stream>>>(
            v, slot.vt4, slot.svt, slot.iv, 77, lk_pad);
    } else if (head_dim == 80) {
        slot.ensure(80, 128);
        attn_nv4::quant_k_nvfp4_kernel<80, 128><<<dim3(2, 8, batch_ctx), 256, 0, stream>>>(
            k, slot.k4, slot.sk, slot.ik, 77, lk_pad);
        attn_nv4::quant_v_single_nvfp4_kernel<80><<<dim3(10, 8, batch_ctx), 256, 0, stream>>>(
            v, slot.vt4, slot.svt, slot.iv, 77, lk_pad);
    } else if (head_dim == 160) {
        slot.ensure(160, 192);
        attn_nv4::quant_k_nvfp4_kernel<160, 192><<<dim3(2, 8, batch_ctx), 256, 0, stream>>>(
            k, slot.k4, slot.sk, slot.ik, 77, lk_pad);
        attn_nv4::quant_v_single_nvfp4_kernel<160><<<dim3(20, 8, batch_ctx), 256, 0, stream>>>(
            v, slot.vt4, slot.svt, slot.iv, 77, lk_pad);
    } else {
        throw std::invalid_argument("[HyperSM120] Unsupported SD1.5 head_dim in hyper_quant_cross_kv_nvfp4");
    }
}

void hyper_cross_attn_77_nvfp4(int layer_idx, const bf16* q, bf16* out,
                               int batch, int kv_batch, int len_q, int head_dim,
                               cudaStream_t stream) {
    const auto& slot = attn_nv4::g_cross_nv4[layer_idx];
    const int kv_off = kv_batch - batch;
    if (head_dim == 40) {
        attn_nv4::cross_attn_77_nvfp4_kernel<40, 64, 128, 8><<<dim3((len_q + 127) / 128, 8, batch), 256, 0, stream>>>(
            q, slot.k4, slot.sk, slot.vt4, slot.svt, slot.ik, slot.iv, out, len_q, kv_off);
    } else if (head_dim == 80) {
        attn_nv4::cross_attn_77_nvfp4_kernel<80, 128, 128, 8><<<dim3((len_q + 127) / 128, 8, batch), 256, 0, stream>>>(
            q, slot.k4, slot.sk, slot.vt4, slot.svt, slot.ik, slot.iv, out, len_q, kv_off);
    } else if (head_dim == 160) {
        attn_nv4::cross_attn_77_nvfp4_kernel<160, 192, 64, 4><<<dim3((len_q + 63) / 64, 8, batch), 128, 0, stream>>>(
            q, slot.k4, slot.sk, slot.vt4, slot.svt, slot.ik, slot.iv, out, len_q, kv_off);
    } else {
        throw std::invalid_argument("[HyperSM120] Unsupported SD1.5 head_dim in hyper_cross_attn_77_nvfp4");
    }
}

void hyper_attn_release() {
    attn_nv4::g_nv4_scratch.release();
    for (int i = 0; i < 16; ++i) attn_nv4::g_cross_nv4[i].release();
}

} // namespace hyper