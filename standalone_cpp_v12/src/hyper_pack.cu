// ============================================================================
// HyperSM120 — Clean-Slate V10.1 Novel Runtime for RTX 5060 (SM120a / GB206)
// Split File: hyper_pack.cu (Zero-CUTLASS Activation Packers & GroupNorm Stats)
//
// Compiles in ~2 seconds with zero CUTLASS headers:
//   1. Single-Kernel Vectorized Deterministic GroupNorm Stats (16B/8B/4B loads,
//      zero atomicAdd, zero partials buffer, zero finalize kernel launch).
//   2. 58.4% Same-Lane Horizontal Register-Shift 3x3 Conv Pack (warp8g) +
//      precomputed per-channel affine GN float2{scale, shift}.
//   3. Option B Interleaved-GEGLU Pack (hyper_fused_geglu_interleaved_pack) +
//      legacy split-half GEGLU, fused LN/QKV, fused Res+LN, fused Res, & Linear.
//   4. Load-time SfK swizzle (hyper_swizzle_sfk_u8).
// ============================================================================

#include "hyper_sm120_core.h"
#include <cstdlib>

namespace hyper {

// ----------------------------------------------------------------------------
// 0. Public API Declarations (linked by hyper_unet_graph.cu)
// ----------------------------------------------------------------------------
void hyper_swizzle_sfk_u8(const uint8_t* src, uint8_t* dst, int n, int k_groups, cudaStream_t stream);

void hyper_gn_stats_coalesced(
    const bf16* x, const bf16* bias_in, const bf16* temb,
    float* stats_buf, int batch, int hw, int c, float eps, cudaStream_t stream);

void hyper_pack_linear(
    const bf16* x, const bf16* gain, uint32_t signs,
    int rows, int cin, int k, uint8_t* dst, uint8_t* sf, cudaStream_t stream);

void hyper_pack_conv3x3(
    const bf16* x_nhwc, const bf16* gain, uint32_t signs,
    int batch, int h, int w, int cin, int stride, int k,
    uint8_t* dst, uint8_t* sf, cudaStream_t stream);

void hyper_pack_conv3x3_gn_silu(
    const bf16* x_nhwc, const bf16* bias_in, const bf16* temb,
    const bf16* gamma, const bf16* beta, const float* stats_buf,
    const bf16* gain, uint32_t signs,
    int batch, int h, int w, int cin, int k,
    uint8_t* dst, uint8_t* sf, cudaStream_t stream);

void hyper_gn_pack_1x1(
    const bf16* x, const bf16* gamma, const bf16* beta,
    const bf16* gain, uint32_t signs,
    uint8_t* dst, uint8_t* sf, float* stats_buf,
    int batch, int hw, int c, int k, float eps, cudaStream_t stream);

void hyper_fused_ln_pack_qkv(
    const bf16* y_raw, const bf16* bias_in,
    const bf16* ln_w, const bf16* ln_b, bf16* y_out,
    const bf16* gq, uint32_t sq, uint8_t* pq, uint8_t* sfq,
    const bf16* gk, uint32_t sk, uint8_t* pk, uint8_t* sfk,
    const bf16* gv, uint32_t sv, uint8_t* pv, uint8_t* sfv,
    int rows, int c, int k, cudaStream_t stream);

void hyper_fused_res_ln_pack(
    bf16* y_inout, const bf16* o_raw, const bf16* bias_in,
    const bf16* ln_w, const bf16* ln_b,
    const bf16* gain, uint32_t signs,
    uint8_t* dst, uint8_t* sf,
    int rows, int c, int k, cudaStream_t stream);

void hyper_fused_geglu_pack(
    const bf16* ff_raw, const bf16* ff_bias,
    const bf16* gain, uint32_t signs,
    uint8_t* dst, uint8_t* sf,
    int rows, int d_ff, cudaStream_t stream);

// Option B: Interleaved-GEGLU (reads adjacent [val_0..7, gate_0..7] from EVT-bias-fused ff0)
void hyper_fused_geglu_interleaved_pack(
    const bf16* ff_interleaved_biased,
    const bf16* gain, uint32_t signs,
    uint8_t* dst, uint8_t* sf,
    int rows, int d_ff, cudaStream_t stream);

void hyper_fused_res_pack(
    const bf16* y_in, const bf16* o_raw, const bf16* bias_in,
    const bf16* gain, uint32_t signs,
    uint8_t* dst, uint8_t* sf,
    int rows, int c, int k, cudaStream_t stream);

// ============================================================================
// PART 2: SINGLE-KERNEL GN STATS + REGISTER-SHIFT 3x3 + INTERLEAVED-GEGLU
// ============================================================================
namespace pack {

__device__ __forceinline__ void warp8g_zero_store(
    int row, int real_rows, int k256, int k_total,
    uint8_t* __restrict__ dst, uint8_t* __restrict__ sf) {
    const int lane = threadIdx.x & 31;
    reinterpret_cast<uint32_t*>(dst)[size_t(row) * (k_total >> 3) + size_t(k256) * 32 + lane] = 0u;
    if ((lane & 15) == 0) {
        const int kt = k256 * 2 + (lane >> 4);
        *reinterpret_cast<uint32_t*>(sf + sm120_sfk_u32_offset(row, kt, k_total))
            = (row < real_rows) ? 0x3b3b3b3bu : 0x7f7f7f7fu;
    }
}

__device__ __forceinline__ Warp8gMxFp4Out quant_bf16x8_u4(
    uint4 vx, uint4 vg, uint32_t smask) {
    const auto* x2 = reinterpret_cast<const bf162*>(&vx);
    const auto* g2 = reinterpret_cast<const bf162*>(&vg);
    const float2 fx0 = __bfloat1622float2(x2[0]), fx1 = __bfloat1622float2(x2[1]);
    const float2 fx2 = __bfloat1622float2(x2[2]), fx3 = __bfloat1622float2(x2[3]);
    const float2 fg0 = __bfloat1622float2(g2[0]), fg1 = __bfloat1622float2(g2[1]);
    const float2 fg2 = __bfloat1622float2(g2[2]), fg3 = __bfloat1622float2(g2[3]);
    return warp8g_fwht32_mxfp4(
        fx0.x, fx0.y, fx1.x, fx1.y, fx2.x, fx2.y, fx3.x, fx3.y,
        fg0.x, fg0.y, fg1.x, fg1.y, fg2.x, fg2.y, fg3.x, fg3.y, smask);
}

// ---- Load-time SfK swizzle ----
__global__ void swizzle_sfk_u8_kernel(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst,
                                      int n, int np_128, int k_groups) {
    const int g = blockIdx.x * blockDim.x + threadIdx.x;
    const int r = blockIdx.y * blockDim.y + threadIdx.y;
    if (r >= np_128 || g >= k_groups) return;
    const uint8_t v = (r < n) ? src[size_t(r) * k_groups + g] : uint8_t(127);
    const size_t tile = size_t(r >> 7) * (k_groups >> 2) + (g >> 2);
    dst[tile * 512 + (r & 31) * 16 + ((r >> 5) & 3) * 4 + (g & 3)] = v;
}

// ---- Single-Kernel Vectorized Deterministic GroupNorm Stats ----
template <int VEC, bool HAS_ADD>
__global__ void __launch_bounds__(256) gn_stats_single_vec_kernel(
    const bf16* __restrict__ x, const bf16* __restrict__ bias_in, const bf16* __restrict__ temb,
    float* __restrict__ stats, int hw, int c, float eps) {
    const int bg   = blockIdx.x;
    const int b    = bg >> 5;
    const int g    = bg & 31;
    const int gc   = c >> 5;
    const int c0   = g * gc;
    const int gcv  = gc / VEC;
    const int cv   = c / VEC;
    const int tid  = threadIdx.x;

    __shared__ float sAdd[80];
    if constexpr (HAS_ADD) {
        if (tid < gc) {
            float a = 0.0f;
            if (bias_in) a += __bfloat162float(__ldg(&bias_in[c0 + tid]));
            if (temb)    a += __bfloat162float(__ldg(&temb[c0 + tid]));
            sAdd[tid] = a;
        }
        __syncthreads();
    }

    const int n_vecs = hw * gcv;
    float s = 0.0f, sq = 0.0f;

    if constexpr (VEC == 8) {
        const uint4* xb = reinterpret_cast<const uint4*>(x + size_t(b) * hw * c + c0);
        for (int i = tid; i < n_vecs; i += 256) {
            const int p   = i / gcv;
            const int lcv = i - p * gcv;
            const uint4 vx = __ldg(&xb[size_t(p) * cv + lcv]);
            const auto* p2 = reinterpret_cast<const bf162*>(&vx);
            const int lc0  = lcv * 8;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(p2[j]);
                float v0 = f.x, v1 = f.y;
                if constexpr (HAS_ADD) {
                    const float2 a2 = *reinterpret_cast<const float2*>(&sAdd[lc0 + j * 2]);
                    v0 += a2.x; v1 += a2.y;
                }
                s  += v0 + v1;
                sq += v0 * v0 + v1 * v1;
            }
        }
    } else if constexpr (VEC == 4) {
        const uint2* xb = reinterpret_cast<const uint2*>(x + size_t(b) * hw * c + c0);
        for (int i = tid; i < n_vecs; i += 256) {
            const int p   = i / gcv;
            const int lcv = i - p * gcv;
            const uint2 vx = __ldg(&xb[size_t(p) * cv + lcv]);
            const auto* p2 = reinterpret_cast<const bf162*>(&vx);
            const int lc0  = lcv * 4;
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const float2 f = __bfloat1622float2(p2[j]);
                float v0 = f.x, v1 = f.y;
                if constexpr (HAS_ADD) {
                    const float2 a2 = *reinterpret_cast<const float2*>(&sAdd[lc0 + j * 2]);
                    v0 += a2.x; v1 += a2.y;
                }
                s  += v0 + v1;
                sq += v0 * v0 + v1 * v1;
            }
        }
    } else {
        const bf162* xb = reinterpret_cast<const bf162*>(x + size_t(b) * hw * c + c0);
        for (int i = tid; i < n_vecs; i += 256) {
            const int p   = i / gcv;
            const int lcv = i - p * gcv;
            const bf162 vx = __ldg(&xb[size_t(p) * cv + lcv]);
            const float2 f = __bfloat1622float2(vx);
            float v0 = f.x, v1 = f.y;
            if constexpr (HAS_ADD) {
                const float2 a2 = *reinterpret_cast<const float2*>(&sAdd[lcv * 2]);
                v0 += a2.x; v1 += a2.y;
            }
            s  += v0 + v1;
            sq += v0 * v0 + v1 * v1;
        }
    }

    const int lane = tid & 31, warp = tid >> 5;
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        s  += __shfl_xor_sync(kFullMask, s,  d);
        sq += __shfl_xor_sync(kFullMask, sq, d);
    }
    __shared__ float sS[8], sQ[8];
    if (lane == 0) { sS[warp] = s; sQ[warp] = sq; }
    __syncthreads();
    if (warp == 0) {
        float ts = (lane < 8) ? sS[lane] : 0.0f;
        float tq = (lane < 8) ? sQ[lane] : 0.0f;
        #pragma unroll
        for (int d = 4; d >= 1; d >>= 1) {
            ts += __shfl_xor_sync(kFullMask, ts, d);
            tq += __shfl_xor_sync(kFullMask, tq, d);
        }
        if (lane == 0) {
            const float inv_n = 1.0f / float(hw * gc);
            const float mean  = ts * inv_n;
            const float var   = fmaxf(tq * inv_n - mean * mean, 0.0f);
            stats[bg * 2 + 0] = mean;
            stats[bg * 2 + 1] = rsqrtf(var + eps);
        }
    }
}

// ---- Linear Pack (warp8g, 128-bit LDG, zero-tile skip) ----
__global__ void __launch_bounds__(256) pack_linear_v8_kernel(
    const bf16* __restrict__ x, const bf16* __restrict__ scale, uint32_t signs,
    int rows, int cin, int k, uint8_t* __restrict__ dst, uint8_t* __restrict__ sf) {
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int k256 = blockIdx.x;
    const int pos0 = blockIdx.y * 32 + warp * 4;

    if (k256 * 256 >= cin) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) warp8g_zero_store(pos0 + i, rows, k256, k, dst, sf);
        return;
    }

    const int col8 = k256 * 256 + lane * 8;
    const uint4 vg = __ldg(reinterpret_cast<const uint4*>(scale + col8));
    const uint32_t smask = extract_fwht_sign_mask(signs);
    const bf16 z1 = __float2bfloat16_rn(0.0f);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = pos0 + i;
        if (row >= rows) {
            warp8g_zero_store(row, rows, k256, k, dst, sf);
        } else {
            uint4 vx = make_uint4(0u, 0u, 0u, 0u);
            if (col8 + 7 < cin) {
                vx = *reinterpret_cast<const uint4*>(x + size_t(row) * cin + col8);
            } else if (col8 < cin) {
                const bf16* px = x + size_t(row) * cin + col8;
                bf16* dst_b = reinterpret_cast<bf16*>(&vx);
                #pragma unroll
                for (int j = 0; j < 8; ++j) dst_b[j] = (col8 + j < cin) ? px[j] : z1;
            }
            const auto enc = quant_bf16x8_u4(vx, vg, smask);
            warp8g_store_mxfp4(enc, row, rows, k256, k, dst, sf);
        }
    }
}

// ---- Novel 58.4% Same-Lane Horizontal Register-Shift 3x3 MXFP4 Conv Pack ----
template <int CH, int TH, int TW>
struct alignas(16) ConvPatch {
    static constexpr int PATCH  = (TW + 2) * (TH + 2);
    static constexpr int stride = CH + 8;
    bf16   data[PATCH][stride];
    float2 affine[CH]; // .x = rstd * gamma, .y = (bias + emb - mean) * scale + beta
};

struct ConvInput {
    const bf16*  x;
    const bf16*  bias;
    const bf16*  emb;
    const bf16*  gamma;
    const bf16*  beta;
    const float* stats;
    const bf16*  gain;
    uint32_t     signs;
    int          h, w, channels, k;
};

template <int CH, int TH, int TW, bool GN, int NTHREADS>
__device__ __forceinline__ void load_conv_patch(
    ConvPatch<CH, TH, TW>& p, const ConvInput& x,
    int b, int y, int col, int c0, int c_first, int c_last, int c_end8, int tid) {
    if constexpr (GN) {
        if (tid < CH) {
            const int c = c0 + tid;
            if (c < c_end8) {
                const int group   = b * 32 + c / (x.channels / 32);
                const float2 st   = __ldg(reinterpret_cast<const float2*>(x.stats) + group);
                const float gamma = __bfloat162float(__ldg(x.gamma + c));
                const float beta  = __bfloat162float(__ldg(x.beta + c));
                float add = 0.0f;
                if (x.bias) add += __bfloat162float(__ldg(x.bias + c));
                if (x.emb)  add += __bfloat162float(__ldg(x.emb + c));
                const float scale = st.y * gamma;
                const float shift = __fmaf_rn(add - st.x, scale, beta);
                p.affine[tid] = make_float2(scale, shift);
            } else {
                p.affine[tid] = make_float2(0.0f, 0.0f);
            }
        }
        __syncthreads();
    }

    constexpr int PATCH    = (TW + 2) * (TH + 2);
    constexpr int C_U4     = CH / 8;
    constexpr int TOTAL_U4 = PATCH * C_U4;

    #pragma unroll
    for (int idx = tid; idx < TOTAL_U4; idx += NTHREADS) {
        const int pos = idx / C_U4;
        const int c8  = (idx - pos * C_U4) * 8;
        const int gc  = c0 + c8;
        const int py  = pos / (TW + 2);
        const int px  = pos - py * (TW + 2);
        const int iy  = y + py - 1;
        const int ix  = col + px - 1;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (gc < c_end8 && unsigned(iy) < unsigned(x.h) && unsigned(ix) < unsigned(x.w)) {
            const size_t pixel = (size_t(b) * x.h + iy) * x.w + ix;
            v = __ldg(reinterpret_cast<const uint4*>(x.x + pixel * x.channels + gc));
            if constexpr (GN) {
                auto* pairs = reinterpret_cast<bf162*>(&v);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int c   = c8 + j * 2;
                    const int gcj = gc + j * 2;
                    if (gcj + 1 < c_first || gcj > c_last) continue;
                    const float2 f  = __bfloat1622float2(pairs[j]);
                    const float4 af = *reinterpret_cast<const float4*>(p.affine + c);
                    const float a   = __fmaf_rn(f.x, af.x, af.y);
                    const float d   = __fmaf_rn(f.y, af.z, af.w);
                    pairs[j] = __floats2bfloat162_rn(fast_silu(a), fast_silu(d));
                }
            }
        }
        *reinterpret_cast<uint4*>(&p.data[pos][c8]) = v;
    }
    __syncthreads();
}

// V12. 512 K columns advance by 512/9 channels. After 9 CTAs
// the channel origin advances by 512 (aligned), so addresses repeat.
// One vector per lane: 8 relative offsets with reuse bits in the high bit.
template<int TW> struct alignas(16) TapTable {
    unsigned short offsets[9][64][8]{};
    constexpr TapTable() {
        for (int phase=0;phase<9;phase++)
            for (int l=0;l<64;l++)
                for (int j=0;j<8;j++){
                    int k=phase*512+l*8+j, tap=k%9;
                    int c=k/9-((phase*512/9)&~7);
                    offsets[phase][l][j]=((tap/3)*(TW+2)+tap%3)*72+c+
                        ((j<7 && tap%3<2)?32768:0);
                }
    }
};
template<int TW> __device__ TapTable<TW> tap_table{};
template <int TH, int TW, bool GN, int NTHREADS, int MIN_BLKS, int Plan=0>
__global__ void __launch_bounds__(NTHREADS, MIN_BLKS) pack_conv3x3_hyper_kernel(
    ConvInput x, uint8_t* __restrict__ packed, uint8_t* __restrict__ sf) {
    __shared__ ConvPatch<64, TH, TW> p;
    const int tid  = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;

    const int tiles_x  = x.w / TW;
    const int tx       = (blockIdx.y % tiles_x) * TW;
    const int ty       = (blockIdx.y / tiles_x) * TH;
    const int b        = blockIdx.z;
    const int col_base = blockIdx.x * 512;
    const int col_end  = min(x.k, col_base + 512) - 1;
    const int c_first  = col_base / 9;
    const int c_last   = min(x.channels - 1, col_end / 9);
    const int c0       = c_first & ~7;
    const int c_end8   = min(x.channels, (c_last + 8) & ~7);

    load_conv_patch<64, TH, TW, GN, NTHREADS>(
        p, x, b, ty, tx, c0, c_first, c_last, c_end8, tid);

    const int k256 = blockIdx.x * 2 + (warp & 1);
    if (k256 * 256 >= x.k) return;

    const int col8 = k256 * 256 + lane * 8;
    const uint4 vg = __ldg(reinterpret_cast<const uint4*>(x.gain + col8));
    const auto* g2 = reinterpret_cast<const bf162*>(&vg);
    const float2 fg0 = __bfloat1622float2(g2[0]), fg1 = __bfloat1622float2(g2[1]);
    const float2 fg2 = __bfloat1622float2(g2[2]), fg3 = __bfloat1622float2(g2[3]);

    uint16_t off[8];
    uint32_t shift_mask = 0u;
    constexpr int P_STRIDE = ConvPatch<64, TH, TW>::stride;
    if constexpr (Plan!=0) {
        const uint4 meta=__ldg(reinterpret_cast<const uint4*>(
            tap_table<TW>.offsets[blockIdx.x%9][tid&63]));
        #pragma unroll
        for (int j=0;j<8;j++){
            unsigned v=reinterpret_cast<const unsigned short*>(&meta)[j];
            off[j]=v&32767;
            shift_mask|=(v>>15)<<j;
        }
    } else {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c  = (col8 + j) / 9;
        const int tp = (col8 + j) - c * 9;
        const int ky = tp / 3;
        const int kx = tp - ky * 3;
        off[j] = static_cast<uint16_t>((ky * (TW + 2) + kx) * P_STRIDE + (c - c0));
        // If j < 7 and kx < 2, tap j+1 in this same lane holds (c, ky, kx+1) -> shift across dx!
        if (j < 7 && kx < 2) shift_mask |= (1u << j);
    }

    }
    const uint32_t smask = extract_fwht_sign_mask(x.signs);
    const int dy   = warp >> 1;
    const int row0 = (b * x.h + ty + dy) * x.w + tx;
    const size_t k_stride_u32 = size_t(x.k >> 3);

    uint32_t* d32 = reinterpret_cast<uint32_t*>(packed)
                  + size_t(row0) * k_stride_u32 + size_t(k256) * 32 + lane;
    const int my_kt = k256 * 2 + (lane >> 4);
    uint8_t* s_base = sf + sm120_sfk_u32_offset(row0, my_kt, x.k);
    const bf16* pix = reinterpret_cast<const bf16*>(p.data) + size_t(dy * (TW + 2)) * P_STRIDE;

    // Initial dx=0 load from SMEM into 8 tap registers
    float reg[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) reg[j] = __bfloat162float(pix[off[j]]);

    #pragma unroll 4
    for (int dx = 0; dx < TW; ++dx) {
        const auto q = warp8g_fwht32_mxfp4(
            reg[0], reg[1], reg[2], reg[3], reg[4], reg[5], reg[6], reg[7],
            fg0.x, fg0.y, fg1.x, fg1.y, fg2.x, fg2.y, fg3.x, fg3.y, smask);

        d32[size_t(dx) * k_stride_u32] = q.q;
        const uint32_t sc = q.e;
        const uint32_t s1 = __shfl_down_sync(kFullMask, sc, 4);
        const uint32_t s2 = __shfl_down_sync(kFullMask, sc, 8);
        const uint32_t s3 = __shfl_down_sync(kFullMask, sc, 12);
        if ((lane & 15) == 0) {
            *reinterpret_cast<uint32_t*>(s_base + dx * 16) = sc | (s1 << 8) | (s2 << 16) | (s3 << 24);
        }

        if (dx + 1 < TW) {
            pix += P_STRIDE;
            // Shift left in ascending order (j=0..6): reg[j] reads reg[j+1] before reg[j+1] is overwritten!
            #pragma unroll
            for (int j = 0; j < 7; ++j) {
                reg[j] = (Plan!=2 && ((shift_mask >> j) & 1u)) ? reg[j + 1] : __bfloat162float(pix[off[j]]);
            }
            reg[7] = __bfloat162float(pix[off[7]]);
        }
    }
}

// Generic warp8g 3x3 packer (covers conv_in cin=4, stride=2 downsamplers, and non-divisible shapes)
template <bool DO_GN>
__global__ void __launch_bounds__(256) pack_conv3x3_generic_v8_kernel(
    const bf16* __restrict__ x, const bf16* __restrict__ bias_in, const bf16* __restrict__ temb,
    const bf16* __restrict__ gamma, const bf16* __restrict__ beta, const float* __restrict__ stats_buf,
    const bf16* __restrict__ scale, uint32_t signs,
    int batch, int h, int w, int cin, int stride, int k,
    uint8_t* __restrict__ dst, uint8_t* __restrict__ sf) {
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int k256 = blockIdx.x;
    const int row  = blockIdx.y * 8 + warp;
    const int oh   = (h + stride - 1) / stride;
    const int ow   = (w + stride - 1) / stride;
    const int real_rows = batch * oh * ow;

    if (row >= real_rows) {
        warp8g_zero_store(row, real_rows, k256, k, dst, sf);
        return;
    }

    const int col8 = k256 * 256 + lane * 8;
    const int row_y = row / ow, ox = row - row_y * ow;
    const int b = row_y / oh, oy = row_y - b * oh;
    const bf16* xb = x + size_t(b) * h * w * cin;
    const int gc = max(1, cin >> 5);

    const uint4 vg = __ldg(reinterpret_cast<const uint4*>(scale + col8));
    const auto* g2 = reinterpret_cast<const bf162*>(&vg);
    const float2 fg0 = __bfloat1622float2(g2[0]), fg1 = __bfloat1622float2(g2[1]);
    const float2 fg2 = __bfloat1622float2(g2[2]), fg3 = __bfloat1622float2(g2[3]);

    float e[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c = (col8 + j) / 9;
        if (c < cin) {
            const int tp = (col8 + j) - c * 9;
            const int ky = (tp >= 3) + (tp >= 6), kx = tp - ky * 3;
            const int iy = oy * stride + ky - 1, ix = ox * stride + kx - 1;
            if (unsigned(iy) < unsigned(h) && unsigned(ix) < unsigned(w)) {
                float fv = __bfloat162float(__ldg(&xb[(size_t(iy) * w + ix) * cin + c]));
                if constexpr (DO_GN) {
                    if (bias_in) fv += __bfloat162float(__ldg(&bias_in[c]));
                    if (temb)    fv += __bfloat162float(__ldg(&temb[c]));
                    const int bg = (b << 5) | (c / gc);
                    const float out = (fv - stats_buf[bg * 2]) * stats_buf[bg * 2 + 1]
                                    * __bfloat162float(__ldg(&gamma[c])) + __bfloat162float(__ldg(&beta[c]));
                    fv = fast_silu(out);
                }
                e[j] = fv;
            }
        }
    }
    const auto enc = warp8g_fwht32_mxfp4(
        e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7],
        fg0.x, fg0.y, fg1.x, fg1.y, fg2.x, fg2.y, fg3.x, fg3.y,
        extract_fwht_sign_mask(signs));
    warp8g_store_mxfp4(enc, row, real_rows, k256, k, dst, sf);
}

// ---- Fused GroupNorm Apply -> 1x1 warp8g Pack (precomputed affine per batch) ----
__global__ void __launch_bounds__(256) gn_pack_1x1_v8_kernel(
    const bf16* __restrict__ x, const bf16* __restrict__ gamma, const bf16* __restrict__ beta,
    const float* __restrict__ stats, const bf16* __restrict__ gain, uint32_t signs,
    int batch, int hw, int c, int k, uint8_t* __restrict__ dst, uint8_t* __restrict__ sf) {
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int k256 = blockIdx.x;
    const int pos0 = blockIdx.y * 32 + warp * 4;
    const int rows = batch * hw;

    if (k256 * 256 >= c) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) warp8g_zero_store(pos0 + i, rows, k256, k, dst, sf);
        return;
    }

    const int col8 = k256 * 256 + lane * 8;
    const int gc   = c >> 5;
    const bool vc  = (col8 + 7 < c);

    const uint4 vg_sc = __ldg(reinterpret_cast<const uint4*>(gain + col8));
    const auto* sc2   = reinterpret_cast<const bf162*>(&vg_sc);
    const float2 fg0 = __bfloat1622float2(sc2[0]), fg1 = __bfloat1622float2(sc2[1]);
    const float2 fg2 = __bfloat1622float2(sc2[2]), fg3 = __bfloat1622float2(sc2[3]);

    float gm[8]{}, bt[8]{};
    int g_idx[8]{};
    if (vc) {
        const uint4 vgm = __ldg(reinterpret_cast<const uint4*>(gamma + col8));
        const uint4 vbt = __ldg(reinterpret_cast<const uint4*>(beta  + col8));
        const auto* gm2 = reinterpret_cast<const bf162*>(&vgm);
        const auto* bt2 = reinterpret_cast<const bf162*>(&vbt);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 g_f = __bfloat1622float2(gm2[j]);
            const float2 b_f = __bfloat1622float2(bt2[j]);
            gm[j * 2 + 0] = g_f.x; gm[j * 2 + 1] = g_f.y;
            bt[j * 2 + 0] = b_f.x; bt[j * 2 + 1] = b_f.y;
            g_idx[j * 2 + 0] = (col8 + j * 2 + 0) / gc;
            g_idx[j * 2 + 1] = (col8 + j * 2 + 1) / gc;
        }
    }
    const uint32_t smask = extract_fwht_sign_mask(signs);

    const int b0 = (pos0 < rows) ? (pos0 / hw) : 0;
    float aff_s[8]{}, aff_b[8]{};
    if (vc) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float2 st = __ldg(reinterpret_cast<const float2*>(stats) + ((b0 << 5) | g_idx[j]));
            aff_s[j] = st.y * gm[j];
            aff_b[j] = __fmaf_rn(-st.x, aff_s[j], bt[j]);
        }
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = pos0 + i;
        if (row >= rows) {
            warp8g_zero_store(row, rows, k256, k, dst, sf);
        } else {
            float e[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (vc) {
                const uint4 vx = *reinterpret_cast<const uint4*>(x + size_t(row) * c + col8);
                const auto* px2 = reinterpret_cast<const bf162*>(&vx);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(px2[j]);
                    e[j * 2 + 0] = __fmaf_rn(f.x, aff_s[j * 2 + 0], aff_b[j * 2 + 0]);
                    e[j * 2 + 1] = __fmaf_rn(f.y, aff_s[j * 2 + 1], aff_b[j * 2 + 1]);
                }
            }
            const auto enc = warp8g_fwht32_mxfp4(
                e[0], e[1], e[2], e[3], e[4], e[5], e[6], e[7],
                fg0.x, fg0.y, fg1.x, fg1.y, fg2.x, fg2.y, fg3.x, fg3.y, smask);
            warp8g_store_mxfp4(enc, row, rows, k256, k, dst, sf);
        }
    }
}

// ---- Fused [Optional Res + Optional Bias] + LN + 1-Way/3-Way warp8g Pack ----
template <int NUM_OUT, bool ADD_RES, int MAX_C>
__global__ void __launch_bounds__(256) fused_ln_pack_v8_kernel(
    bf16* __restrict__ y_buf, const bf16* __restrict__ o_raw, const bf16* __restrict__ bias_in,
    const bf16* __restrict__ ln_w, const bf16* __restrict__ ln_b,
    const bf16* __restrict__ g0, uint32_t s0, uint8_t* __restrict__ p0, uint8_t* __restrict__ sf0,
    const bf16* __restrict__ g1, uint32_t s1, uint8_t* __restrict__ p1, uint8_t* __restrict__ sf1,
    const bf16* __restrict__ g2, uint32_t s2, uint8_t* __restrict__ p2, uint8_t* __restrict__ sf2,
    int rows, int c, int k) {
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int row  = blockIdx.x * 8 + warp;
    const int k_tiles8 = k >> 8;

    if (row >= rows) {
        for (int k256 = 0; k256 < k_tiles8; ++k256) {
            warp8g_zero_store(row, rows, k256, k, p0, sf0);
            if constexpr (NUM_OUT >= 2) warp8g_zero_store(row, rows, k256, k, p1, sf1);
            if constexpr (NUM_OUT >= 3) warp8g_zero_store(row, rows, k256, k, p2, sf2);
        }
        return;
    }

    __shared__ __align__(16) bf16 sRow[8][MAX_C];
    bf16* my_row = sRow[warp];
    const int c8 = c >> 3;
    uint4*       y_row_u4 = reinterpret_cast<uint4*>(y_buf) + size_t(row) * c8;
    const uint4* o_row_u4 = reinterpret_cast<const uint4*>(o_raw) + size_t(row) * c8;
    const uint4* b_u4     = reinterpret_cast<const uint4*>(bias_in);

    float l_sum = 0.0f, l_sq = 0.0f;
    for (int i = lane; i < c8; i += 32) {
        uint4 vo = o_row_u4[i];
        auto* po2 = reinterpret_cast<bf162*>(&vo);
        if (bias_in) {
            const uint4 vb = __ldg(&b_u4[i]);
            const auto* pb2 = reinterpret_cast<const bf162*>(&vb);
            #pragma unroll
            for (int j = 0; j < 4; ++j) po2[j] = __hadd2(po2[j], pb2[j]);
        }
        if constexpr (ADD_RES) {
            const uint4 vy = y_row_u4[i];
            const auto* py2 = reinterpret_cast<const bf162*>(&vy);
            #pragma unroll
            for (int j = 0; j < 4; ++j) po2[j] = __hadd2(py2[j], po2[j]);
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(po2[j]);
            l_sum += f.x + f.y;
            l_sq  += f.x * f.x + f.y * f.y;
        }
        y_row_u4[i] = vo;
        reinterpret_cast<uint4*>(my_row)[i] = vo;
    }
    #pragma unroll
    for (int d = 16; d >= 1; d >>= 1) {
        l_sum += __shfl_xor_sync(kFullMask, l_sum, d);
        l_sq  += __shfl_xor_sync(kFullMask, l_sq,  d);
    }
    const float inv_c = 1.0f / float(c);
    const float mean  = l_sum * inv_c;
    const float rstd  = rsqrtf(fmaxf(l_sq * inv_c - mean * mean, 0.0f) + 1.e-5f);
    const float neg_m_r = -mean * rstd;

    const uint4* w_u4  = reinterpret_cast<const uint4*>(ln_w);
    const uint4* lb_u4 = reinterpret_cast<const uint4*>(ln_b);
    for (int i = lane; i < c8; i += 32) {
        uint4 vr = reinterpret_cast<uint4*>(my_row)[i];
        const uint4 vw  = __ldg(&w_u4[i]);
        const uint4 vlb = __ldg(&lb_u4[i]);
        auto* pr2 = reinterpret_cast<bf162*>(&vr);
        const auto* pw2  = reinterpret_cast<const bf162*>(&vw);
        const auto* plb2 = reinterpret_cast<const bf162*>(&vlb);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f  = __bfloat1622float2(pr2[j]);
            const float2 gw = __bfloat1622float2(pw2[j]);
            const float2 gb = __bfloat1622float2(plb2[j]);
            pr2[j] = __floats2bfloat162_rn(
                __fmaf_rn(f.x * rstd + neg_m_r, gw.x, gb.x),
                __fmaf_rn(f.y * rstd + neg_m_r, gw.y, gb.y));
        }
        reinterpret_cast<uint4*>(my_row)[i] = vr;
    }
    __syncwarp();

    const uint32_t sm0 = extract_fwht_sign_mask(s0);
    const uint32_t sm1 = (NUM_OUT >= 2) ? extract_fwht_sign_mask(s1) : 0u;
    const uint32_t sm2 = (NUM_OUT >= 3) ? extract_fwht_sign_mask(s2) : 0u;

    for (int k256 = 0; k256 < k_tiles8; ++k256) {
        if (k256 * 256 >= c) {
            warp8g_zero_store(row, rows, k256, k, p0, sf0);
            if constexpr (NUM_OUT >= 2) warp8g_zero_store(row, rows, k256, k, p1, sf1);
            if constexpr (NUM_OUT >= 3) warp8g_zero_store(row, rows, k256, k, p2, sf2);
            continue;
        }
        const int col8 = k256 * 256 + lane * 8;
        uint4 vx = make_uint4(0u, 0u, 0u, 0u);
        if (col8 + 7 < c) vx = *reinterpret_cast<const uint4*>(my_row + col8);

        auto run_s = [&](const bf16* gp, uint32_t sm, uint8_t* pd, uint8_t* sfd) {
            const uint4 vg = __ldg(reinterpret_cast<const uint4*>(gp + col8));
            const auto enc = quant_bf16x8_u4(vx, vg, sm);
            warp8g_store_mxfp4(enc, row, rows, k256, k, pd, sfd);
        };
        run_s(g0, sm0, p0, sf0);
        if constexpr (NUM_OUT >= 2) run_s(g1, sm1, p1, sf1);
        if constexpr (NUM_OUT >= 3) run_s(g2, sm2, p2, sf2);
    }
}

// ---- Legacy Split-Half GEGLU -> warp8g Pack (kept for drop-in compatibility) ----
__global__ void __launch_bounds__(256) fused_geglu_pack_v8_kernel(
    const bf16* __restrict__ ff_raw, const bf16* __restrict__ ff_bias,
    const bf16* __restrict__ gain, uint32_t signs, int rows, int d_ff,
    uint8_t* __restrict__ dst, uint8_t* __restrict__ sf) {
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int k256 = blockIdx.x;
    const int col8 = k256 * 256 + lane * 8;
    const int pos0 = blockIdx.y * 32 + warp * 4;
    const size_t stride = size_t(d_ff) * 2;

    const uint4 vg = __ldg(reinterpret_cast<const uint4*>(gain + col8));
    const auto* g2 = reinterpret_cast<const bf162*>(&vg);
    const float2 fg0 = __bfloat1622float2(g2[0]), fg1 = __bfloat1622float2(g2[1]);
    const float2 fg2 = __bfloat1622float2(g2[2]), fg3 = __bfloat1622float2(g2[3]);

    uint4 vba = make_uint4(0u, 0u, 0u, 0u), vbb = make_uint4(0u, 0u, 0u, 0u);
    if (ff_bias) {
        vba = __ldg(reinterpret_cast<const uint4*>(ff_bias + col8));
        vbb = __ldg(reinterpret_cast<const uint4*>(ff_bias + d_ff + col8));
    }
    const auto* ba2 = reinterpret_cast<const bf162*>(&vba);
    const auto* bb2 = reinterpret_cast<const bf162*>(&vbb);
    const uint32_t smask = extract_fwht_sign_mask(signs);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = pos0 + i;
        if (row >= rows) {
            warp8g_zero_store(row, rows, k256, d_ff, dst, sf);
        } else {
            const size_t base = size_t(row) * stride + col8;
            const uint4 va = *reinterpret_cast<const uint4*>(ff_raw + base);
            const uint4 vb = *reinterpret_cast<const uint4*>(ff_raw + base + d_ff);
            const auto* pa2 = reinterpret_cast<const bf162*>(&va);
            const auto* pb2 = reinterpret_cast<const bf162*>(&vb);

            float out[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const bf162 a = ff_bias ? __hadd2(pa2[j], ba2[j]) : pa2[j];
                const bf162 b = ff_bias ? __hadd2(pb2[j], bb2[j]) : pb2[j];
                const float2 fa = __bfloat1622float2(a);
                const float2 fb = __bfloat1622float2(b);
                out[j * 2 + 0] = fa.x * fast_gelu(fb.x);
                out[j * 2 + 1] = fa.y * fast_gelu(fb.y);
            }
            const auto enc = warp8g_fwht32_mxfp4(
                out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7],
                fg0.x, fg0.y, fg1.x, fg1.y, fg2.x, fg2.y, fg3.x, fg3.y, smask);
            warp8g_store_mxfp4(enc, row, rows, k256, d_ff, dst, sf);
        }
    }
}

// ---- Option B: Interleaved-GEGLU -> warp8g Pack ----
// Expects ff.net.0.proj output interleaved in 8-elem blocks [val_0..7, gate_0..7, ...]
// with ff0.bias already fused via CUTLASS EVT EpilogueMode::Bias:
//   - Single contiguous 32B L2 sector read per lane (zero d_ff stride!)
//   - Zero bias LDG/add instructions
__global__ void __launch_bounds__(256) fused_geglu_interleaved_pack_v9_kernel(
    const bf16* __restrict__ ff_interleaved,
    const bf16* __restrict__ gain, uint32_t signs, int rows, int d_ff,
    uint8_t* __restrict__ dst, uint8_t* __restrict__ sf) {
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int k256 = blockIdx.x;
    const int col8 = k256 * 256 + lane * 8;
    const int pos0 = blockIdx.y * 32 + warp * 4;
    const size_t stride = size_t(d_ff) * 2;

    const uint4 vg = __ldg(reinterpret_cast<const uint4*>(gain + col8));
    const auto* g2 = reinterpret_cast<const bf162*>(&vg);
    const float2 fg0 = __bfloat1622float2(g2[0]), fg1 = __bfloat1622float2(g2[1]);
    const float2 fg2 = __bfloat1622float2(g2[2]), fg3 = __bfloat1622float2(g2[3]);
    const uint32_t smask = extract_fwht_sign_mask(signs);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = pos0 + i;
        if (row >= rows) {
            warp8g_zero_store(row, rows, k256, d_ff, dst, sf);
        } else {
            const size_t base = size_t(row) * stride + size_t(col8) * 2;
            const uint4 va = __ldg(reinterpret_cast<const uint4*>(ff_interleaved + base));
            const uint4 vb = __ldg(reinterpret_cast<const uint4*>(ff_interleaved + base + 8));
            const auto* pa2 = reinterpret_cast<const bf162*>(&va);
            const auto* pb2 = reinterpret_cast<const bf162*>(&vb);

            float out[8];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 fa = __bfloat1622float2(pa2[j]);
                const float2 fb = __bfloat1622float2(pb2[j]);
                out[j * 2 + 0] = fa.x * fast_gelu(fb.x);
                out[j * 2 + 1] = fa.y * fast_gelu(fb.y);
            }
            const auto enc = warp8g_fwht32_mxfp4(
                out[0], out[1], out[2], out[3], out[4], out[5], out[6], out[7],
                fg0.x, fg0.y, fg1.x, fg1.y, fg2.x, fg2.y, fg3.x, fg3.y, smask);
            warp8g_store_mxfp4(enc, row, rows, k256, d_ff, dst, sf);
        }
    }
}

// ---- Fused Residual [+ Optional Bias] -> warp8g Pack ----
__global__ void __launch_bounds__(256) fused_res_pack_v8_kernel(
    const bf16* __restrict__ y_in, const bf16* __restrict__ o_raw, const bf16* __restrict__ bias_in,
    const bf16* __restrict__ gain, uint32_t signs,
    int rows, int c, int k, uint8_t* __restrict__ dst, uint8_t* __restrict__ sf) {
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int k256 = blockIdx.x;
    const int pos0 = blockIdx.y * 32 + warp * 4;

    if (k256 * 256 >= c) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) warp8g_zero_store(pos0 + i, rows, k256, k, dst, sf);
        return;
    }

    const int col8 = k256 * 256 + lane * 8;
    const uint4 vg = __ldg(reinterpret_cast<const uint4*>(gain + col8));
    const uint32_t smask = extract_fwht_sign_mask(signs);
    const bool valid = (col8 + 7 < c);

    uint4 vb = make_uint4(0u, 0u, 0u, 0u);
    if (valid && bias_in) vb = __ldg(reinterpret_cast<const uint4*>(bias_in + col8));
    const auto* pb2 = reinterpret_cast<const bf162*>(&vb);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int row = pos0 + i;
        if (row >= rows) {
            warp8g_zero_store(row, rows, k256, k, dst, sf);
        } else {
            uint4 vx = make_uint4(0u, 0u, 0u, 0u);
            if (valid) {
                const size_t idx = size_t(row) * c + col8;
                const uint4 vy = *reinterpret_cast<const uint4*>(y_in + idx);
                const uint4 vo = *reinterpret_cast<const uint4*>(o_raw + idx);
                const auto* py2 = reinterpret_cast<const bf162*>(&vy);
                const auto* po2 = reinterpret_cast<const bf162*>(&vo);
                auto* dst2 = reinterpret_cast<bf162*>(&vx);
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const bf162 t = bias_in ? __hadd2(po2[j], pb2[j]) : po2[j];
                    dst2[j] = __hadd2(py2[j], t);
                }
            }
            const auto enc = quant_bf16x8_u4(vx, vg, smask);
            warp8g_store_mxfp4(enc, row, rows, k256, k, dst, sf);
        }
    }
}

template <bool GN>
static void launch_conv3x3_tiled(ConvInput x, int batch, uint8_t* dst, uint8_t* sf, cudaStream_t stream) {
    static const int plan=[](){const char* p=std::getenv("HYPER_PACK_PLAN");return p?std::atoi(p):0;}();
    const int gx = (x.k + 511) / 512;
    if ((x.h % 8 == 0) && (x.w % 16 == 0) && (x.h * x.w >= 1024)) {
        const dim3 grid(gx, (x.h / 8) * (x.w / 16), batch);
        if (plan==1) pack_conv3x3_hyper_kernel<8, 16, GN, 512, 2,1><<<grid, 512, 0, stream>>>(x, dst, sf);
        else if (plan==2) pack_conv3x3_hyper_kernel<8, 16, GN, 512, 2,2><<<grid, 512, 0, stream>>>(x, dst, sf);
        else pack_conv3x3_hyper_kernel<8, 16, GN, 512, 2><<<grid, 512, 0, stream>>>(x, dst, sf);
    } else if ((x.h % 8 == 0) && (x.w % 8 == 0) && (x.h * x.w >= 256)) {
        const dim3 grid(gx, (x.h / 8) * (x.w / 8), batch);
        if (plan==1) pack_conv3x3_hyper_kernel<8, 8, GN, 512, 2,1><<<grid, 512, 0, stream>>>(x, dst, sf);
        else if (plan==2) pack_conv3x3_hyper_kernel<8, 8, GN, 512, 2,2><<<grid, 512, 0, stream>>>(x, dst, sf);
        else pack_conv3x3_hyper_kernel<8, 8, GN, 512, 2><<<grid, 512, 0, stream>>>(x, dst, sf);
    } else {
        const dim3 grid(gx, (x.h / 4) * (x.w / 8), batch);
        if (plan==1) pack_conv3x3_hyper_kernel<4, 8, GN, 256, 4,1><<<grid, 256, 0, stream>>>(x, dst, sf);
        else if (plan==2) pack_conv3x3_hyper_kernel<4, 8, GN, 256, 4,2><<<grid, 256, 0, stream>>>(x, dst, sf);
        else pack_conv3x3_hyper_kernel<4, 8, GN, 256, 4><<<grid, 256, 0, stream>>>(x, dst, sf);
    }
}

inline bool conv3x3_tiled_eligible(int h, int w, int batch, int c, int k) {
    return (h % 4 == 0) && (w % 8 == 0) && ((batch * h * w) % 128 == 0)
        && c >= 32 && (c % 64 == 0) && ((k & 255) == 0) && (k == ((9 * c + 255) & ~255));
}

} // namespace pack

// ----------------------------------------------------------------------------
// Public Packing & Stats Dispatchers
// ----------------------------------------------------------------------------
void hyper_swizzle_sfk_u8(const uint8_t* src, uint8_t* dst, int n, int k_groups, cudaStream_t stream) {
    const int np_128 = round_up_128(n);
    dim3 block(32, 8), grid((k_groups + 31) / 32, (np_128 + 7) / 8);
    pack::swizzle_sfk_u8_kernel<<<grid, block, 0, stream>>>(src, dst, n, np_128, k_groups);
}

void hyper_gn_stats_coalesced(
    const bf16* x, const bf16* bias_in, const bf16* temb,
    float* stats_buf, int batch, int hw, int c, float eps, cudaStream_t stream) {
    const int blocks = batch * 32;
    const int gc     = c >> 5;
    const bool has_add = (bias_in != nullptr || temb != nullptr);
    if ((gc & 7) == 0) {
        if (has_add) pack::gn_stats_single_vec_kernel<8, true ><<<blocks, 256, 0, stream>>>(x, bias_in, temb, stats_buf, hw, c, eps);
        else         pack::gn_stats_single_vec_kernel<8, false><<<blocks, 256, 0, stream>>>(x, nullptr, nullptr, stats_buf, hw, c, eps);
    } else if ((gc & 3) == 0) {
        if (has_add) pack::gn_stats_single_vec_kernel<4, true ><<<blocks, 256, 0, stream>>>(x, bias_in, temb, stats_buf, hw, c, eps);
        else         pack::gn_stats_single_vec_kernel<4, false><<<blocks, 256, 0, stream>>>(x, nullptr, nullptr, stats_buf, hw, c, eps);
    } else {
        if (has_add) pack::gn_stats_single_vec_kernel<2, true ><<<blocks, 256, 0, stream>>>(x, bias_in, temb, stats_buf, hw, c, eps);
        else         pack::gn_stats_single_vec_kernel<2, false><<<blocks, 256, 0, stream>>>(x, nullptr, nullptr, stats_buf, hw, c, eps);
    }
}

void hyper_pack_linear(
    const bf16* x, const bf16* gain, uint32_t signs,
    int rows, int cin, int k, uint8_t* dst, uint8_t* sf, cudaStream_t stream) {
    const int mp = round_up_128(rows);
    dim3 threads(32, 8), grid(k / 256, mp / 32);
    pack::pack_linear_v8_kernel<<<grid, threads, 0, stream>>>(x, gain, signs, rows, cin, k, dst, sf);
}

void hyper_pack_conv3x3(
    const bf16* x_nhwc, const bf16* gain, uint32_t signs,
    int batch, int h, int w, int cin, int stride, int k,
    uint8_t* dst, uint8_t* sf, cudaStream_t stream) {
    if (stride == 1 && pack::conv3x3_tiled_eligible(h, w, batch, cin, k)) {
        pack::ConvInput in{x_nhwc, nullptr, nullptr, nullptr, nullptr, nullptr, gain, signs, h, w, cin, k};
        pack::launch_conv3x3_tiled<false>(in, batch, dst, sf, stream);
        return;
    }
    const int oh = (h + stride - 1) / stride;
    const int ow = (w + stride - 1) / stride;
    const int mp = round_up_128(batch * oh * ow);
    dim3 threads(32, 8), grid(k / 256, mp / 8);
    pack::pack_conv3x3_generic_v8_kernel<false><<<grid, threads, 0, stream>>>(
        x_nhwc, nullptr, nullptr, nullptr, nullptr, nullptr, gain, signs,
        batch, h, w, cin, stride, k, dst, sf);
}

void hyper_pack_conv3x3_gn_silu(
    const bf16* x_nhwc, const bf16* bias_in, const bf16* temb,
    const bf16* gamma, const bf16* beta, const float* stats_buf,
    const bf16* gain, uint32_t signs,
    int batch, int h, int w, int cin, int k,
    uint8_t* dst, uint8_t* sf, cudaStream_t stream) {
    if (pack::conv3x3_tiled_eligible(h, w, batch, cin, k)) {
        pack::ConvInput in{x_nhwc, bias_in, temb, gamma, beta, stats_buf, gain, signs, h, w, cin, k};
        pack::launch_conv3x3_tiled<true>(in, batch, dst, sf, stream);
        return;
    }
    const int mp = round_up_128(batch * h * w);
    dim3 threads(32, 8), grid(k / 256, mp / 8);
    pack::pack_conv3x3_generic_v8_kernel<true><<<grid, threads, 0, stream>>>(
        x_nhwc, bias_in, temb, gamma, beta, stats_buf, gain, signs,
        batch, h, w, cin, 1, k, dst, sf);
}

void hyper_gn_pack_1x1(
    const bf16* x, const bf16* gamma, const bf16* beta,
    const bf16* gain, uint32_t signs,
    uint8_t* dst, uint8_t* sf, float* stats_buf,
    int batch, int hw, int c, int k, float eps, cudaStream_t stream) {
    hyper_gn_stats_coalesced(x, nullptr, nullptr, stats_buf, batch, hw, c, eps, stream);
    const int mp = round_up_128(batch * hw);
    dim3 threads(32, 8), grid(k / 256, mp / 32);
    pack::gn_pack_1x1_v8_kernel<<<grid, threads, 0, stream>>>(
        x, gamma, beta, stats_buf, gain, signs, batch, hw, c, k, dst, sf);
}

void hyper_fused_ln_pack_qkv(
    const bf16* y_raw, const bf16* bias_in,
    const bf16* ln_w, const bf16* ln_b, bf16* y_out,
    const bf16* gq, uint32_t sq, uint8_t* pq, uint8_t* sfq,
    const bf16* gk, uint32_t sk, uint8_t* pk, uint8_t* sfk,
    const bf16* gv, uint32_t sv, uint8_t* pv, uint8_t* sfv,
    int rows, int c, int k, cudaStream_t stream) {
    const int mp = round_up_128(rows);
    dim3 threads(32, 8), grid(mp / 8);
    if (c <= 320) {
        pack::fused_ln_pack_v8_kernel<3, false, 320><<<grid, threads, 0, stream>>>(
            y_out, y_raw, bias_in, ln_w, ln_b, gq, sq, pq, sfq, gk, sk, pk, sfk, gv, sv, pv, sfv, rows, c, k);
    } else if (c <= 640) {
        pack::fused_ln_pack_v8_kernel<3, false, 640><<<grid, threads, 0, stream>>>(
            y_out, y_raw, bias_in, ln_w, ln_b, gq, sq, pq, sfq, gk, sk, pk, sfk, gv, sv, pv, sfv, rows, c, k);
    } else {
        pack::fused_ln_pack_v8_kernel<3, false, 1280><<<grid, threads, 0, stream>>>(
            y_out, y_raw, bias_in, ln_w, ln_b, gq, sq, pq, sfq, gk, sk, pk, sfk, gv, sv, pv, sfv, rows, c, k);
    }
}

void hyper_fused_res_ln_pack(
    bf16* y_inout, const bf16* o_raw, const bf16* bias_in,
    const bf16* ln_w, const bf16* ln_b,
    const bf16* gain, uint32_t signs,
    uint8_t* dst, uint8_t* sf,
    int rows, int c, int k, cudaStream_t stream) {
    const int mp = round_up_128(rows);
    dim3 threads(32, 8), grid(mp / 8);
    if (c <= 320) {
        pack::fused_ln_pack_v8_kernel<1, true, 320><<<grid, threads, 0, stream>>>(
            y_inout, o_raw, bias_in, ln_w, ln_b, gain, signs, dst, sf,
            nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, rows, c, k);
    } else if (c <= 640) {
        pack::fused_ln_pack_v8_kernel<1, true, 640><<<grid, threads, 0, stream>>>(
            y_inout, o_raw, bias_in, ln_w, ln_b, gain, signs, dst, sf,
            nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, rows, c, k);
    } else {
        pack::fused_ln_pack_v8_kernel<1, true, 1280><<<grid, threads, 0, stream>>>(
            y_inout, o_raw, bias_in, ln_w, ln_b, gain, signs, dst, sf,
            nullptr, 0, nullptr, nullptr, nullptr, 0, nullptr, nullptr, rows, c, k);
    }
}

void hyper_fused_geglu_pack(
    const bf16* ff_raw, const bf16* ff_bias,
    const bf16* gain, uint32_t signs,
    uint8_t* dst, uint8_t* sf,
    int rows, int d_ff, cudaStream_t stream) {
    const int mp = round_up_128(rows);
    dim3 threads(32, 8), grid(d_ff / 256, mp / 32);
    pack::fused_geglu_pack_v8_kernel<<<grid, threads, 0, stream>>>(
        ff_raw, ff_bias, gain, signs, rows, d_ff, dst, sf);
}

void hyper_fused_geglu_interleaved_pack(
    const bf16* ff_interleaved_biased,
    const bf16* gain, uint32_t signs,
    uint8_t* dst, uint8_t* sf,
    int rows, int d_ff, cudaStream_t stream) {
    const int mp = round_up_128(rows);
    dim3 threads(32, 8), grid(d_ff / 256, mp / 32);
    pack::fused_geglu_interleaved_pack_v9_kernel<<<grid, threads, 0, stream>>>(
        ff_interleaved_biased, gain, signs, rows, d_ff, dst, sf);
}

void hyper_fused_res_pack(
    const bf16* y_in, const bf16* o_raw, const bf16* bias_in,
    const bf16* gain, uint32_t signs,
    uint8_t* dst, uint8_t* sf,
    int rows, int c, int k, cudaStream_t stream) {
    const int mp = round_up_128(rows);
    dim3 threads(32, 8), grid(k / 256, mp / 32);
    pack::fused_res_pack_v8_kernel<<<grid, threads, 0, stream>>>(
        y_in, o_raw, bias_in, gain, signs, rows, c, k, dst, sf);
}

} // namespace hyper
