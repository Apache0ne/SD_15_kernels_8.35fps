#include "hyper_sm120_core.h"
#include "hyper_implicit.h"
#include "test7_layout.h"
#include "clip_tokenizer.h"
#include "safetensors.h"
#include <cublasLt.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
namespace hyper {
void hyper_self_attn_nvfp4(const bf16* q, const bf16* k, const bf16* v, bf16* out,
int batch, int len, int head_dim, cudaStream_t stream);
void hyper_quant_cross_kv_nvfp4(int layer_idx, const bf16* k, const bf16* v,
int batch_ctx, int head_dim, cudaStream_t stream);
void hyper_cross_attn_77_nvfp4(int layer_idx, const bf16* q, bf16* out,
int batch, int kv_batch, int len_q, int head_dim,
cudaStream_t stream);
void hyper_attn_release();
enum class EpilogueMode : uint8_t { Plain = 0, Bias = 1, BiasRes = 2 };
struct BakedHyperGemm {
const void* d_params = nullptr;
dim3 grid{0, 0, 0};
dim3 block{0, 0, 0};
int smem_bytes = 0;
uint8_t variant = 0;
EpilogueMode epilogue = EpilogueMode::Plain;
};
size_t hyper_gemm_params_slot_bytes();
size_t hyper_gemm_max_workspace_bytes(int m, int n, int k);
void hyper_gemm_init_device();
void hyper_gemm_immediate(
const uint8_t* a, const uint8_t* sa, const uint8_t* w, const uint8_t* sw,
const bf16* bias, const bf16* residual, bf16* y,
EpilogueMode epilogue, int m, int n, int k,
void* work, size_t work_bytes, cudaStream_t stream);
void hyper_gemm_bake(
const uint8_t* a, const uint8_t* sa, const uint8_t* w, const uint8_t* sw,
const bf16* bias, const bf16* residual, bf16* y,
EpilogueMode epilogue, int m, int n, int k,
void* d_ws, size_t ws_bytes, void* h_param_dst, void* d_param_addr,
BakedHyperGemm* out, cudaStream_t stream);
void hyper_gemm_release_tma_fence(cudaStream_t stream);
void hyper_gemm_launch_baked(const BakedHyperGemm& g, cudaStream_t stream);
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
namespace detail {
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
static uint16_t f32_to_bf16_host(float f) {
uint32_t u; std::memcpy(&u, &f, 4);
return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
static float bf16_to_f32_host(uint16_t u) {
const uint32_t bits = uint32_t(u) << 16;
float f; std::memcpy(&f, &bits, 4); return f;
}
static float f16_to_f32_host(uint16_t h) {
const uint32_t s = (h & 0x8000u) << 16, e = (h >> 10) & 0x1Fu, m = h & 0x03FFu;
uint32_t out;
if (e == 0) {
if (m == 0) out = s;
else { float f = float(m) * (1.0f / float(1 << 24)); std::memcpy(&out, &f, 4); out |= s; }
} else if (e == 31) out = s | 0x7F800000u | (m << 13);
else out = s | ((e + 112) << 23) | (m << 13);
float f; std::memcpy(&f, &out, 4); return f;
}
static uint8_t f32_to_e4m3_host(float x) {
const float ax = std::min(std::fabs(x), 448.0f);
const uint8_t sgn = (x < 0.0f) ? 0x80u : 0x00u;
if (ax < 1.953125e-3f) return sgn; // < 2^-9
int e = int(std::floor(std::log2(ax)));
if (e < -6) {
int m = int(std::lrint(ax * 512.0f));
return uint8_t(sgn | std::min(7, std::max(0, m)));
}
const float step = std::ldexp(1.0f, e - 3);
int q = int(std::lrint((ax - std::ldexp(1.0f, e)) / step));
if (q >= 8) { q = 0; ++e; }
const int eb = e + 7;
if (eb >= 15) return uint8_t(sgn | 0x7Eu); // max finite 448.0
return uint8_t(sgn | (eb << 3) | (q & 7));
}
struct LtPlan {
cublasLtMatmulDesc_t op = nullptr;
cublasLtMatrixLayout_t la = nullptr, lb = nullptr, lc = nullptr;
cublasLtMatmulAlgo_t algo{};
bool has_algo = false;
};
static std::unordered_map<uint64_t, LtPlan>& lt_cache() {
static std::unordered_map<uint64_t, LtPlan> c;
return c;
}
static void lt_gemm_cached(
cublasLtHandle_t lt, cudaDataType_t dtype,
const void* A, const void* Bw, void* C,
int M, int N, int K, void* ws, size_t ws_bytes, cudaStream_t stream) {
const uint64_t tag = (dtype == CUDA_R_16F) ? 1ULL : 2ULL;
const uint64_t key = (tag << 60) | (uint64_t(M) << 40) | (uint64_t(N) << 20) | uint64_t(K);
auto& cache = lt_cache();
auto it = cache.find(key);
if (it == cache.end()) {
LtPlan pl{};
cublasOperation_t transT = CUBLAS_OP_T, transN = CUBLAS_OP_N;
cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &transT, sizeof(transT));
cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &transN, sizeof(transN));
cublasLtMatrixLayoutCreate(&pl.la, dtype, K, N, K);
cublasLtMatrixLayoutCreate(&pl.lb, dtype, K, M, K);
cublasLtMatrixLayoutCreate(&pl.lc, dtype, N, M, N);
cublasLtMatmulPreference_t pref = nullptr;
cublasLtMatmulPreferenceCreate(&pref);
cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
cublasLtMatmulHeuristicResult_t heur{};
int found = 0;
cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, pref, 1, &heur, &found);
cublasLtMatmulPreferenceDestroy(pref);
if (found) { pl.algo = heur.algo; pl.has_algo = true; }
it = cache.emplace(key, pl).first;
}
const auto& pl = it->second;
const float alpha = 1.0f, beta = 0.0f;
if (cublasLtMatmul(lt, pl.op, &alpha, Bw, pl.la, A, pl.lb, &beta, C, pl.lc, C, pl.lc,
pl.has_algo ? &pl.algo : nullptr, ws, ws_bytes, stream) != CUBLAS_STATUS_SUCCESS)
throw std::runtime_error("[HyperSM120] cuBLASLt matmul failed");
}
static void lt_gemm_fp8_cached(
cublasLtHandle_t lt,
const void* A_fp8, const float* d_scale_a,
const void* Bw_fp8, const float* d_scale_w,
void* C_bf16, int M, int N, int K,
void* ws, size_t ws_bytes, cudaStream_t stream) {
const uint64_t key = (3ULL << 60) | (uint64_t(M) << 40) | (uint64_t(N) << 20) | uint64_t(K);
auto& cache = lt_cache();
auto it = cache.find(key);
if (it == cache.end()) {
LtPlan pl{};
cublasOperation_t transT = CUBLAS_OP_T, transN = CUBLAS_OP_N;
cublasLtMatmulDescCreate(&pl.op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSA, &transT, sizeof(transT));
cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_TRANSB, &transN, sizeof(transN));
cublasLtMatrixLayoutCreate(&pl.la, CUDA_R_8F_E4M3, K, N, K);
cublasLtMatrixLayoutCreate(&pl.lb, CUDA_R_8F_E4M3, K, M, K);
cublasLtMatrixLayoutCreate(&pl.lc, CUDA_R_16BF, N, M, N);
cublasLtMatmulPreference_t pref = nullptr;
cublasLtMatmulPreferenceCreate(&pref);
cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes));
cublasLtMatmulHeuristicResult_t heur{};
int found = 0;
cublasLtMatmulAlgoGetHeuristic(lt, pl.op, pl.la, pl.lb, pl.lc, pl.lc, pref, 1, &heur, &found);
cublasLtMatmulPreferenceDestroy(pref);
if (found) { pl.algo = heur.algo; pl.has_algo = true; }
it = cache.emplace(key, pl).first;
}
auto& pl = it->second;
cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &d_scale_w, sizeof(d_scale_w));
cublasLtMatmulDescSetAttribute(pl.op, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &d_scale_a, sizeof(d_scale_a));
const float alpha = 1.0f, beta = 0.0f;
if (cublasLtMatmul(lt, pl.op, &alpha, Bw_fp8, pl.la, A_fp8, pl.lb, &beta, C_bf16, pl.lc, C_bf16, pl.lc,
pl.has_algo ? &pl.algo : nullptr, ws, ws_bytes, stream) != CUBLAS_STATUS_SUCCESS)
throw std::runtime_error("[HyperSM120] cuBLASLt FP8 matmul failed");
}
__global__ void __launch_bounds__(256) silu_1d_bf16_kernel(const bf16* __restrict__ x, bf16* __restrict__ y, int n) {
const int i = blockIdx.x * 256 + threadIdx.x;
if (i < n) y[i] = __float2bfloat16_rn(fast_silu(__bfloat162float(x[i])));
}
__global__ void __launch_bounds__(256) add_bias_1d_u4_kernel(
uint4* __restrict__ y, const uint4* __restrict__ bias, int total_u4, int cols8) {
const int idx = blockIdx.x * 256 + threadIdx.x;
if (idx >= total_u4) return;
uint4 vy = y[idx];
const uint4 vb = __ldg(&bias[idx % cols8]);
auto* py2 = reinterpret_cast<bf162*>(&vy);
const auto* pb2 = reinterpret_cast<const bf162*>(&vb);
#pragma unroll
for (int j = 0; j < 4; ++j) py2[j] = __hadd2(py2[j], pb2[j]);
y[idx] = vy;
}
__global__ void __launch_bounds__(256) trim_add_bias_8to4_kernel(
const bf16* __restrict__ src, const bf16* __restrict__ bias, bf16* __restrict__ dst, int rows) {
const int idx = blockIdx.x * 256 + threadIdx.x;
if (idx >= rows * 4) return;
const int r = idx >> 2, c = idx & 3;
dst[idx] = __float2bfloat16_rn(__bfloat162float(src[size_t(r) * 8 + c]) + __bfloat162float(__ldg(&bias[c])));
}
__global__ void __launch_bounds__(256) concat_1d_u4_kernel(
const uint4* __restrict__ a, const uint4* __restrict__ b, uint4* __restrict__ out,
int total_u4, int ca8, int cb8) {
const int idx = blockIdx.x * 256 + threadIdx.x;
if (idx >= total_u4) return;
const int tot8 = ca8 + cb8, r = idx / tot8, col = idx - r * tot8;
out[idx] = (col < ca8) ? __ldg(&a[size_t(r) * ca8 + col])
: __ldg(&b[size_t(r) * cb8 + (col - ca8)]);
}
__global__ void __launch_bounds__(256) upsample2x_1d_u4_kernel(
const uint4* __restrict__ in, uint4* __restrict__ out,
int total_u4, int h, int w, int c8) {
const int idx = blockIdx.x * 256 + threadIdx.x;
if (idx >= total_u4) return;
const int p = idx / c8, col = idx - p * c8;
const int oh = h * 2, ow = w * 2;
const int ox = p % ow, p2 = p / ow, oy = p2 % oh, b = p2 / oh;
out[idx] = __ldg(&in[((size_t(b) * h + (oy >> 1)) * w + (ox >> 1)) * c8 + col]);
}
__global__ void __launch_bounds__(256) gn_apply_silu_1d_u4_kernel(
const uint4* __restrict__ x, const uint4* __restrict__ gamma, const uint4* __restrict__ beta,
const float* __restrict__ stats, uint4* __restrict__ y,
int total_u4, int hw, int c8, int gc) {
const int idx = blockIdx.x * 256 + threadIdx.x;
if (idx >= total_u4) return;
const int row = idx / c8, cid = idx - row * c8, b = row / hw, col0 = cid << 3;
uint4 vx = __ldg(&x[idx]);
const uint4 vg = __ldg(&gamma[cid]), vb = __ldg(&beta[cid]);
auto* px2 = reinterpret_cast<bf162*>(&vx);
const auto* pg2 = reinterpret_cast<const bf162*>(&vg);
const auto* pb2 = reinterpret_cast<const bf162*>(&vb);
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int bg0 = (b << 5) | ((col0 + j * 2 + 0) / gc);
const int bg1 = (b << 5) | ((col0 + j * 2 + 1) / gc);
const float2 fx = __bfloat1622float2(px2[j]), fg = __bfloat1622float2(pg2[j]), fb = __bfloat1622float2(pb2[j]);
px2[j] = __floats2bfloat162_rn(
fast_silu((fx.x - stats[bg0 * 2]) * stats[bg0 * 2 + 1] * fg.x + fb.x),
fast_silu((fx.y - stats[bg1 * 2]) * stats[bg1 * 2 + 1] * fg.y + fb.y));
}
y[idx] = vx;
}
__device__ __forceinline__ uint4 philox4x32_10(uint32_t c0, uint32_t c1, uint32_t k0, uint32_t k1) {
uint4 c = make_uint4(c0, c1, 0u, 0u);
constexpr uint32_t M0 = 0xD2511F53u, M1 = 0xCD9E8D57u, W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;
#pragma unroll
for (int r = 0; r < 10; ++r) {
const uint32_t hi0 = __umulhi(M0, c.x), lo0 = M0 * c.x;
const uint32_t hi1 = __umulhi(M1, c.z), lo1 = M1 * c.z;
c = make_uint4(hi1 ^ c.y ^ k0, lo1, hi0 ^ c.w ^ k1, lo0);
k0 += W0; k1 += W1;
}
return c;
}
__device__ __forceinline__ float2 box_muller(uint32_t u0, uint32_t u1) {
constexpr float inv = 2.3283064365386963e-10f;
const float a = (float(u0) + 0.5f) * inv, b = (float(u1) + 0.5f) * inv;
const float r = sqrtf(-2.0f * logf(fmaxf(a, 1e-37f)));
float s, c; sincosf(6.2831853071795864769f * b, &s, &c);
return make_float2(r * c, r * s);
}
__global__ void __launch_bounds__(256) philox_randn_bf16_dyn_kernel(
bf16* __restrict__ out, int n, const DeviceStepControl* __restrict__ ctrl, uint64_t offset) {
const int idx4 = blockIdx.x * 256 + threadIdx.x, base = idx4 * 4;
if (base >= n) return;
const uint64_t seed = ctrl->seed, ctr = offset + uint64_t(idx4);
const uint4 r = philox4x32_10(uint32_t(ctr), uint32_t(ctr >> 32), uint32_t(seed), uint32_t(seed >> 32));
const float2 g0 = box_muller(r.x, r.y), g1 = box_muller(r.z, r.w);
if (base + 3 < n) {
auto* p2 = reinterpret_cast<bf162*>(out + base);
p2[0] = __floats2bfloat162_rn(g0.x, g0.y);
p2[1] = __floats2bfloat162_rn(g1.x, g1.y);
} else {
if (base + 0 < n) out[base + 0] = __float2bfloat16_rn(g0.x);
if (base + 1 < n) out[base + 1] = __float2bfloat16_rn(g0.y);
if (base + 2 < n) out[base + 2] = __float2bfloat16_rn(g1.x);
}
}
__global__ void __launch_bounds__(256) dup_b2_bf16_kernel(const bf16* __restrict__ z1, bf16* __restrict__ z2, int elems) {
const int i = blockIdx.x * 256 + threadIdx.x;
if (i < elems) { const bf16 v = z1[i]; z2[i] = v; z2[i + elems] = v; }
}
__global__ void __launch_bounds__(256) lcm_step_dyn_kernel(
const bf16* __restrict__ eps_b, const bf16* __restrict__ z_in, bf16* __restrict__ z_out,
bf16* __restrict__ cfg_delta, float delta_decay,
int elems, bool guided, const DeviceStepControl* __restrict__ ctrl,
float inv_sqrt_a, float sqrt_1ma, float c_out, float c_skip,
float sqrt_a_prev, float sqrt_1ma_prev, uint64_t noise_offset) {
const int idx4 = blockIdx.x * 256 + threadIdx.x, base = idx4 * 4;
if (base >= elems) return;
const uint64_t seed = ctrl->seed, ctr = noise_offset + uint64_t(idx4);
const float cfg = ctrl->cfg;
const uint4 r = philox4x32_10(uint32_t(ctr), uint32_t(ctr >> 32), uint32_t(seed), uint32_t(seed >> 32));
const float2 g0 = box_muller(r.x, r.y), g1 = box_muller(r.z, r.w);
const float ns[4] = {g0.x, g0.y, g1.x, g1.y};
#pragma unroll
for (int j = 0; j < 4; ++j) {
const int i = base + j;
if (i >= elems) break;
float eps = __bfloat162float(eps_b[i]);
if (guided) {
const float diff = __bfloat162float(eps_b[i + elems]) - eps;
if (cfg_delta) cfg_delta[i] = __float2bfloat16_rn(diff);
eps = eps + cfg * diff;
} else if (cfg_delta && delta_decay > 0.0f) {
eps = eps + (cfg - 1.0f) * delta_decay * __bfloat162float(cfg_delta[i]);
}
const float z = __bfloat162float(z_in[i]);
const float den = c_out * ((z - sqrt_1ma * eps) * inv_sqrt_a) + c_skip * z;
z_out[i] = __float2bfloat16_rn(sqrt_a_prev * den + sqrt_1ma_prev * ns[j]);
}
}
// V11: two neighboring 2x2 windows share a fixed budget of 4 or 6 tokens.
// SSE of a group = sum of pairwise squared distances / group size.
template<int MODE>
__global__ void tome_adaptive(const bf16* x, bf16* dst, uint8_t* map) {
    constexpr int budget = MODE == 1 ? 6 : 4;
    int t=threadIdx.x, side=t>>5, lane=t&31;
    int tile=blockIdx.y*512+blockIdx.x;
    int base=(tile/16)*128+(tile%16)*4+2*side;
    __shared__ float costs[2][5];
    __shared__ int labels[2][5], count[2];
    __shared__ float2 pixel[2][4][160];
    float ab=0,ac=0,ad=0,bc=0,bd=0,cd=0;
    auto dist=[](float2 a,float2 b){
        float u=a.x-b.x,v=a.y-b.y;
        return u*u+v*v;
    };
    #pragma unroll
    for(int j=lane;j<160;j+=32){
        float2 v[4];
        #pragma unroll
        for(int i=0;i<4;i++){
            int p=base+(i&1)+(i>>1)*64;
            v[i]=__bfloat1622float2(reinterpret_cast<const bf162*>(x)[160*p+j]);
            pixel[side][i][j]=v[i];
        }
        ab+=dist(v[0],v[1]); ac+=dist(v[0],v[2]); ad+=dist(v[0],v[3]);
        bc+=dist(v[1],v[2]); bd+=dist(v[1],v[3]); cd+=dist(v[2],v[3]);
    }
    #pragma unroll
    for(int s=16;s;s>>=1){
        ab+=__shfl_down_sync(kFullMask,ab,s); ac+=__shfl_down_sync(kFullMask,ac,s);
        ad+=__shfl_down_sync(kFullMask,ad,s); bc+=__shfl_down_sync(kFullMask,bc,s);
        bd+=__shfl_down_sync(kFullMask,bd,s); cd+=__shfl_down_sync(kFullMask,cd,s);
    }
    if(!lane){
        auto offer=[&](int n,float cost,int mask){
            if(cost<costs[side][n]){ costs[side][n]=cost; labels[side][n]=mask; }
        };
        costs[side][1]=(ab+ac+ad+bc+bd+cd)*0.25f; labels[side][1]=0;
        costs[side][4]=0; labels[side][4]=0xe4;
        costs[side][2]=(ab+cd)*0.5f; labels[side][2]=0x50;
        offer(2,(ac+bd)*0.5f,0x44); offer(2,(ad+bc)*0.5f,0x14);
        offer(2,(ab+ac+bc)/3.f,0x40); offer(2,(ab+ad+bd)/3.f,0x10);
        offer(2,(ac+ad+cd)/3.f,0x04); offer(2,(bc+bd+cd)/3.f,0x54);
        costs[side][3]=ab*0.5f; labels[side][3]=0x90;
        offer(3,ac*0.5f,0x84); offer(3,ad*0.5f,0x24);
        offer(3,bc*0.5f,0x94); offer(3,bd*0.5f,0x64); offer(3,cd*0.5f,0xa4);
    }
    __syncthreads();
    if(t==0){
        constexpr int mid=budget/2;
        int best=mid;
        float err=costs[0][mid]+costs[1][mid];
        for(int d=-1;d<=1;d+=2){
            float e=costs[0][mid+d]+costs[1][mid-d];
            if(e<err){best=mid+d;err=e;}
        }
        count[0]=best; count[1]=budget-best;
    }
    __syncthreads();
    int mask=labels[side][count[side]], offset=side?count[0]:0;
    if(lane<4) map[base+(lane&1)+(lane>>1)*64]=offset+((mask>>(2*lane))&3);
    for(int g=0;g<count[side];g++){
        #pragma unroll
        for(int j=lane;j<160;j+=32){
            float a=0,b=0,n=0;
            #pragma unroll
            for(int i=0;i<4;i++){
                if(((mask>>(2*i))&3)==g){
                    float2 f=pixel[side][i][j]; a+=f.x;b+=f.y;n++;
                }
            }
            reinterpret_cast<bf162*>(dst)[(tile*budget+offset+g)*160+j]=__floats2bfloat162_rn(a/n,b/n);
        }
    }
}
template<int MODE>
__global__ void tome_restore(const bf16* y,const bf16* x,const uint8_t* map,bf16* out){
    constexpr int budget=MODE==1?6:4;
    int idx=(blockIdx.y*gridDim.x+blockIdx.x)*256+threadIdx.x;
    int p=idx/40, tile=(p/128)*16+(p%64)/4;
    uint4 a=reinterpret_cast<const uint4*>(y)[(tile*budget+map[p])*40+idx%40];
    uint4 b=reinterpret_cast<const uint4*>(x)[idx];
    #pragma unroll
    for(int i=0;i<4;i++) reinterpret_cast<bf162*>(&a)[i]=__hadd2(reinterpret_cast<bf162*>(&a)[i],reinterpret_cast<bf162*>(&b)[i]);
    reinterpret_cast<uint4*>(out)[idx]=a;
}
__global__ void __launch_bounds__(256) compute_z0_f32_kernel(
const bf16* __restrict__ z, const bf16* __restrict__ eps, float* __restrict__ z0,
int elems, float inv_sqrt_ab, float sqrt_1mab) {
const int i = blockIdx.x * 256 + threadIdx.x;
if (i < elems) z0[i] = (__bfloat162float(z[i]) - sqrt_1mab * __bfloat162float(eps[i])) * inv_sqrt_ab;
}
using fp16 = __half;
__global__ void __launch_bounds__(256) clip_embed_kernel(
const int32_t* __restrict__ ids, const fp16* __restrict__ tok_emb,
const fp16* __restrict__ pos_emb, fp16* __restrict__ out) {
const int row = blockIdx.x, pos = row % 77, tok = ids[row];
for (int c = threadIdx.x; c < 768; c += 256)
out[size_t(row) * 768 + c] = __float2half_rn(
__half2float(tok_emb[size_t(tok) * 768 + c]) + __half2float(pos_emb[size_t(pos) * 768 + c]));
}
template <typename OutT>
__global__ void __launch_bounds__(256) clip_ln_kernel(
const fp16* __restrict__ x, const fp16* __restrict__ w, const fp16* __restrict__ b, OutT* __restrict__ out) {
const int row = blockIdx.x, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const fp16* xr = x + size_t(row) * 768;
float s = 0.0f, sq = 0.0f;
for (int c = tid; c < 768; c += 256) { const float v = __half2float(xr[c]); s += v; sq += v * v; }
#pragma unroll
for (int d = 16; d >= 1; d >>= 1) { s += __shfl_xor_sync(kFullMask, s, d); sq += __shfl_xor_sync(kFullMask, sq, d); }
__shared__ float sS[8], sQ[8];
if (lane == 0) { sS[warp] = s; sQ[warp] = sq; }
__syncthreads();
if (warp == 0) {
float ts = (lane < 8) ? sS[lane] : 0.0f, tq = (lane < 8) ? sQ[lane] : 0.0f;
#pragma unroll
for (int d = 4; d >= 1; d >>= 1) { ts += __shfl_xor_sync(kFullMask, ts, d); tq += __shfl_xor_sync(kFullMask, tq, d); }
if (lane == 0) { const float m = ts / 768.0f; sS[0] = m; sQ[0] = rsqrtf(fmaxf(tq / 768.0f - m * m, 0.0f) + 1e-5f); }
}
__syncthreads();
const float m = sS[0], r = sQ[0];
OutT* yr = out + size_t(row) * 768;
for (int c = tid; c < 768; c += 256) {
const float v = (__half2float(xr[c]) - m) * r * __half2float(w[c]) + __half2float(b[c]);
if constexpr (std::is_same_v<OutT, bf16>) yr[c] = __float2bfloat16_rn(v);
else yr[c] = __float2half_rn(v);
}
}
__global__ void __launch_bounds__(128) clip_causal_attn_kernel(
const fp16* __restrict__ qkv, const fp16* __restrict__ qkv_b, fp16* __restrict__ out) {
const int head = blockIdx.x, batch = blockIdx.y, tid = threadIdx.x;
__shared__ float sQ[77][64], sK[77][64], sV[77][64];
const fp16* base = qkv + size_t(batch) * 77 * 2304;
const int h0 = head * 64;
for (int idx = tid; idx < 77 * 64; idx += 128) {
const int t = idx >> 6, d = idx & 63;
const fp16* row = base + size_t(t) * 2304;
sQ[t][d] = __half2float(row[h0 + d]) + __half2float(qkv_b[h0 + d]);
sK[t][d] = __half2float(row[768 + h0 + d]) + __half2float(qkv_b[768 + h0 + d]);
sV[t][d] = __half2float(row[1536 + h0 + d]) + __half2float(qkv_b[1536 + h0 + d]);
}
__syncthreads();
if (tid < 77) {
float scores[77], mx = -INFINITY;
for (int j = 0; j <= tid; ++j) {
float dot = 0.0f;
#pragma unroll 8
for (int d = 0; d < 64; ++d) dot += sQ[tid][d] * sK[j][d];
dot *= 0.125f; scores[j] = dot; mx = fmaxf(mx, dot);
}
float sum = 0.0f;
for (int j = 0; j <= tid; ++j) { scores[j] = expf(scores[j] - mx); sum += scores[j]; }
const float inv = 1.0f / sum;
fp16* dst = out + (size_t(batch) * 77 + tid) * 768 + h0;
for (int d = 0; d < 64; ++d) {
float acc = 0.0f;
for (int j = 0; j <= tid; ++j) acc += scores[j] * sV[j][d];
dst[d] = __float2half_rn(acc * inv);
}
}
}
__global__ void __launch_bounds__(256) clip_bias_quick_gelu_kernel(fp16* __restrict__ x, const fp16* __restrict__ b, int rows) {
const int idx = blockIdx.x * 256 + threadIdx.x;
if (idx < rows * 3072) {
const float v = __half2float(x[idx]) + __half2float(b[idx % 3072]);
x[idx] = __float2half_rn(v / (1.0f + expf(-1.702f * v)));
}
}
__global__ void __launch_bounds__(256) clip_res_bias_kernel(fp16* __restrict__ x, const fp16* __restrict__ add, const fp16* __restrict__ b, int rows) {
const int idx = blockIdx.x * 256 + threadIdx.x;
if (idx < rows * 768)
x[idx] = __float2half_rn(__half2float(x[idx]) + __half2float(add[idx]) + __half2float(b[idx % 768]));
}
class HyperClipEncoder {
struct Layer { void *ln1_w, *ln1_b, *qkv_w, *qkv_b, *out_w, *out_b, *ln2_w, *ln2_b, *fc1_w, *fc1_b, *fc2_w, *fc2_b; };
void *tok_emb_ = nullptr, *pos_emb_ = nullptr, *fln_w_ = nullptr, *fln_b_ = nullptr;
Layer layers_[12]{};
int32_t* d_ids_ = nullptr;
void *d_x_ = nullptr, *d_ln_ = nullptr, *d_qkv_ = nullptr, *d_att_ = nullptr, *d_mlp_ = nullptr, *d_out_ = nullptr, *d_ws_ = nullptr;
cublasLtHandle_t lt_ = nullptr;
std::vector<void*> allocs_;
public:
~HyperClipEncoder() { for (void* p : allocs_) cudaFree(p); }
void load(const std::string& path, cublasLtHandle_t lt, cudaStream_t stream) {
lt_ = lt;
sd15::SafeTensorsFile sf(path);
auto gpu = [&](size_t bytes) {
void* p = nullptr; cuda_check(cudaMalloc(&p, align_up(bytes)), "CLIP cudaMalloc");
allocs_.push_back(p); return p;
};
auto up = [&](const std::string& k) {
const auto& tv = sf.get(k); void* p = gpu(tv.nbytes);
cudaMemcpyAsync(p, tv.data, tv.nbytes, cudaMemcpyHostToDevice, stream); return p;
};
tok_emb_ = up("text_model.embeddings.token_embedding.weight");
pos_emb_ = up("text_model.embeddings.position_embedding.weight");
fln_w_   = up("text_model.final_layer_norm.weight");
fln_b_   = up("text_model.final_layer_norm.bias");
for (int l = 0; l < 12; ++l) {
const std::string p = "text_model.encoder.layers." + std::to_string(l) + ".";
auto& L = layers_[l];
L.ln1_w = up(p + "layer_norm1.weight"); L.ln1_b = up(p + "layer_norm1.bias");
const auto &qw = sf.get(p + "self_attn.q_proj.weight"), &kw = sf.get(p + "self_attn.k_proj.weight"), &vw = sf.get(p + "self_attn.v_proj.weight");
L.qkv_w = gpu(qw.nbytes * 3);
cudaMemcpyAsync(static_cast<uint8_t*>(L.qkv_w) + 0 * qw.nbytes, qw.data, qw.nbytes, cudaMemcpyHostToDevice, stream);
cudaMemcpyAsync(static_cast<uint8_t*>(L.qkv_w) + 1 * qw.nbytes, kw.data, kw.nbytes, cudaMemcpyHostToDevice, stream);
cudaMemcpyAsync(static_cast<uint8_t*>(L.qkv_w) + 2 * qw.nbytes, vw.data, vw.nbytes, cudaMemcpyHostToDevice, stream);
const auto &qb = sf.get(p + "self_attn.q_proj.bias"), &kb = sf.get(p + "self_attn.k_proj.bias"), &vb = sf.get(p + "self_attn.v_proj.bias");
L.qkv_b = gpu(qb.nbytes * 3);
cudaMemcpyAsync(static_cast<uint8_t*>(L.qkv_b) + 0 * qb.nbytes, qb.data, qb.nbytes, cudaMemcpyHostToDevice, stream);
cudaMemcpyAsync(static_cast<uint8_t*>(L.qkv_b) + 1 * qb.nbytes, kb.data, kb.nbytes, cudaMemcpyHostToDevice, stream);
cudaMemcpyAsync(static_cast<uint8_t*>(L.qkv_b) + 2 * qb.nbytes, vb.data, vb.nbytes, cudaMemcpyHostToDevice, stream);
L.out_w = up(p + "self_attn.out_proj.weight"); L.out_b = up(p + "self_attn.out_proj.bias");
L.ln2_w = up(p + "layer_norm2.weight"); L.ln2_b = up(p + "layer_norm2.bias");
L.fc1_w = up(p + "mlp.fc1.weight"); L.fc1_b = up(p + "mlp.fc1.bias");
L.fc2_w = up(p + "mlp.fc2.weight"); L.fc2_b = up(p + "mlp.fc2.bias");
}
d_ids_ = static_cast<int32_t*>(gpu(2 * 77 * sizeof(int32_t)));
d_x_ = gpu(2 * 77 * 768 * 2); d_ln_ = gpu(2 * 77 * 768 * 2);
d_qkv_ = gpu(2 * 77 * 2304 * 2); d_att_ = gpu(2 * 77 * 768 * 2);
d_mlp_ = gpu(2 * 77 * 3072 * 2); d_out_ = gpu(2 * 77 * 768 * 2);
d_ws_ = gpu(4 * 1024 * 1024);
}
void encode_to_bf16(const int32_t* h_ids, int batch, bf16* d_out_bf16, cudaStream_t stream) {
const int rows = batch * 77; constexpr size_t ws = 4 * 1024 * 1024;
cudaMemcpyAsync(d_ids_, h_ids, size_t(rows) * sizeof(int32_t), cudaMemcpyHostToDevice, stream);
clip_embed_kernel<<<rows, 256, 0, stream>>>(d_ids_, static_cast<const fp16*>(tok_emb_), static_cast<const fp16*>(pos_emb_), static_cast<fp16*>(d_x_));
for (int l = 0; l < 12; ++l) {
const auto& L = layers_[l];
clip_ln_kernel<fp16><<<rows, 256, 0, stream>>>(static_cast<const fp16*>(d_x_), static_cast<const fp16*>(L.ln1_w), static_cast<const fp16*>(L.ln1_b), static_cast<fp16*>(d_ln_));
lt_gemm_cached(lt_, CUDA_R_16F, d_ln_, L.qkv_w, d_qkv_, rows, 2304, 768, d_ws_, ws, stream);
clip_causal_attn_kernel<<<dim3(12, batch), 128, 0, stream>>>(static_cast<const fp16*>(d_qkv_), static_cast<const fp16*>(L.qkv_b), static_cast<fp16*>(d_att_));
lt_gemm_cached(lt_, CUDA_R_16F, d_att_, L.out_w, d_out_, rows, 768, 768, d_ws_, ws, stream);
clip_res_bias_kernel<<<(rows * 768 + 255) / 256, 256, 0, stream>>>(static_cast<fp16*>(d_x_), static_cast<const fp16*>(d_out_), static_cast<const fp16*>(L.out_b), rows);
clip_ln_kernel<fp16><<<rows, 256, 0, stream>>>(static_cast<const fp16*>(d_x_), static_cast<const fp16*>(L.ln2_w), static_cast<const fp16*>(L.ln2_b), static_cast<fp16*>(d_ln_));
lt_gemm_cached(lt_, CUDA_R_16F, d_ln_, L.fc1_w, d_mlp_, rows, 3072, 768, d_ws_, ws, stream);
clip_bias_quick_gelu_kernel<<<(rows * 3072 + 255) / 256, 256, 0, stream>>>(static_cast<fp16*>(d_mlp_), static_cast<const fp16*>(L.fc1_b), rows);
lt_gemm_cached(lt_, CUDA_R_16F, d_mlp_, L.fc2_w, d_out_, rows, 768, 3072, d_ws_, ws, stream);
clip_res_bias_kernel<<<(rows * 768 + 255) / 256, 256, 0, stream>>>(static_cast<fp16*>(d_x_), static_cast<const fp16*>(d_out_), static_cast<const fp16*>(L.fc2_b), rows);
}
clip_ln_kernel<bf16><<<rows, 256, 0, stream>>>(static_cast<const fp16*>(d_x_), static_cast<const fp16*>(fln_w_), static_cast<const fp16*>(fln_b_), d_out_bf16);
}
};
__global__ void __launch_bounds__(128) dwd_prep_input_kernel(
const uint4* __restrict__ h2, const uint4* __restrict__ w2,
const uint4* __restrict__ h3, const uint4* __restrict__ w3,
const float* __restrict__ z0, const bf16* __restrict__ lat_w, const bf16* __restrict__ lat_b,
uint4* __restrict__ out, int h, int w) {
const int p = blockIdx.x;
if (p >= h * w) return;
const int py = p / w, px = p - py * w, tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
__shared__ float sTmp[4];
uint4* row_out = out + size_t(p) * 128;
auto norm_part = [&](const uint4* src, const uint4* wt, int n_u4, float inv_c, int dst_off) {
uint4 v = (tid < n_u4) ? __ldg(&src[size_t(p) * n_u4 + tid]) : make_uint4(0, 0, 0, 0);
float sq = 0.0f;
if (tid < n_u4) {
const auto* p2 = reinterpret_cast<const bf162*>(&v);
#pragma unroll
for (int i = 0; i < 4; ++i) { const float2 f = __bfloat1622float2(p2[i]); sq += f.x * f.x + f.y * f.y; }
}
#pragma unroll
for (int d = 16; d >= 1; d >>= 1) sq += __shfl_xor_sync(kFullMask, sq, d);
if (lane == 0) sTmp[warp] = sq;
__syncthreads();
if (warp == 0) {
float t = (lane < 4) ? sTmp[lane] : 0.0f;
t += __shfl_xor_sync(kFullMask, t, 1); t += __shfl_xor_sync(kFullMask, t, 2);
if (lane == 0) sTmp[0] = rsqrtf(t * inv_c + 1e-6f);
}
__syncthreads();
if (tid < n_u4) {
const float r = sTmp[0];
const uint4 gw = __ldg(&wt[tid]);
auto* p2 = reinterpret_cast<bf162*>(&v);
const auto* pw2 = reinterpret_cast<const bf162*>(&gw);
#pragma unroll
for (int i = 0; i < 4; ++i) {
const float2 f = __bfloat1622float2(p2[i]), g = __bfloat1622float2(pw2[i]);
p2[i] = __floats2bfloat162_rn(f.x * r * g.x, f.y * r * g.y);
}
row_out[dst_off + tid] = v;
}
__syncthreads();
};
norm_part(h2, w2, 80, 1.0f / 640.0f, 0);
norm_part(h3, w3, 40, 1.0f / 320.0f, 80);
__shared__ float sZ[36];
if (tid < 36) {
const int tap = tid >> 2, c = tid & 3, ky = (tap >= 3) + (tap >= 6), kx = tap - ky * 3;
const int iy = py + ky - 1, ix = px + kx - 1;
sZ[tid] = (unsigned(iy) < unsigned(h) && unsigned(ix) < unsigned(w)) ? z0[(size_t(iy) * w + ix) * 4 + c] : 0.0f;
}
__syncthreads();
if (tid < 64) {
float acc = __bfloat162float(__ldg(&lat_b[tid]));
const bf16* wt = lat_w + tid * 36;
#pragma unroll
for (int i = 0; i < 36; ++i) acc += sZ[i] * __bfloat162float(__ldg(&wt[i]));
reinterpret_cast<bf16*>(row_out)[960 + tid] = __float2bfloat16_rn(acc);
}
}
__global__ void __launch_bounds__(128) dwd_film_gemv_kernel(
const uint4* __restrict__ emb, const uint4* __restrict__ w,
const bf16* __restrict__ b, bf16* __restrict__ out, int out_c) {
const int lane = threadIdx.x, warp = threadIdx.y, oc = blockIdx.x * 4 + warp;
if (oc >= out_c) return;
const uint4* wr = w + size_t(oc) * 160;
float acc = 0.0f;
#pragma unroll
for (int i = lane; i < 160; i += 32) {
const uint4 ve = __ldg(&emb[i]), vw = __ldg(&wr[i]);
const auto* pe2 = reinterpret_cast<const bf162*>(&ve), *pw2 = reinterpret_cast<const bf162*>(&vw);
#pragma unroll
for (int j = 0; j < 4; ++j) {
const float2 fe = __bfloat1622float2(pe2[j]), fw = __bfloat1622float2(pw2[j]);
acc += fast_silu(fe.x) * fw.x + fast_silu(fe.y) * fw.y;
}
}
#pragma unroll
for (int d = 16; d >= 1; d >>= 1) acc += __shfl_xor_sync(kFullMask, acc, d);
if (lane == 0) out[oc] = __float2bfloat16_rn(acc + __bfloat162float(b[oc]));
}
__global__ void __launch_bounds__(256) dwd_bf16_amax_kernel(
const uint4* __restrict__ x, uint32_t* __restrict__ d_amax_u32, int n_u4) {
const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
const bf162 z2 = __float2bfloat162_rn(0.0f);
bf162 mx2 = z2;
for (int i = blockIdx.x * 256 + tid; i < n_u4; i += gridDim.x * 256) {
const uint4 v = __ldg(&x[i]);
const auto* p2 = reinterpret_cast<const bf162*>(&v);
#pragma unroll
for (int j = 0; j < 4; ++j) mx2 = __hmax2(mx2, __habs2(p2[j]));
}
const float2 f = __bfloat1622float2(mx2);
uint32_t u = __reduce_max_sync(kFullMask, __float_as_uint(fmaxf(f.x, f.y)));
__shared__ uint32_t sM[8];
if (lane == 0) sM[warp] = u;
__syncthreads();
if (warp == 0) {
uint32_t t = (lane < 8) ? sM[lane] : 0u;
uint32_t res = __reduce_max_sync(kFullMask, t);
if (lane == 0) atomicMax(d_amax_u32, res);
}
}
__global__ void dwd_finalize_fp8_scale_kernel(const uint32_t* __restrict__ d_amax_u32, float* __restrict__ d_scale_pair) {
if (threadIdx.x == 0) {
const float mx = fmaxf(__uint_as_float(*d_amax_u32), 1e-6f);
d_scale_pair[0] = mx / 448.0f; // dequant scale for cuBLASLt
d_scale_pair[1] = 448.0f / mx; // quant inv_scale for im2col
}
}
__device__ __forceinline__ uint2 cvt_u4_bf16_to_fp8x8(uint4 v, float inv_scale) {
const auto* p2 = reinterpret_cast<const bf162*>(&v);
uint16_t q[4];
#pragma unroll
for (int j = 0; j < 4; ++j) {
const float2 f = __bfloat1622float2(p2[j]);
q[j] = __nv_cvt_float2_to_fp8x2(make_float2(f.x * inv_scale, f.y * inv_scale), __NV_SATFINITE, __NV_E4M3);
}
return make_uint2(uint32_t(q[0]) | (uint32_t(q[1]) << 16), uint32_t(q[2]) | (uint32_t(q[3]) << 16));
}
__global__ void __launch_bounds__(256) dwd_quant_linear_fp8_kernel(
const uint4* __restrict__ src, uint2* __restrict__ dst, const float* __restrict__ d_scale_pair, int n_u4) {
const int i = blockIdx.x * 256 + threadIdx.x;
if (i < n_u4) dst[i] = cvt_u4_bf16_to_fp8x8(__ldg(&src[i]), d_scale_pair[1]);
}
template <int C8_SHIFT, int DIL, bool TO_FP8>
__global__ void __launch_bounds__(256) dwd_im2col_strip4_kernel(
const uint4* __restrict__ x, void* __restrict__ col_out,
const float* __restrict__ d_scale_pair, int h, int w) {
constexpr int C8 = 1 << C8_SHIFT;
constexpr int MASK = C8 - 1;
constexpr int K8 = 9 * C8;
constexpr int WIN_W = 4 + 2 * DIL;
constexpr int WIN_SZ = 3 * WIN_W * C8;
__shared__ uint4 sWin[3][WIN_W][C8];
const int px0 = blockIdx.x * 4, py = blockIdx.y, tid = threadIdx.x;
const int iy0 = py - DIL, ix0 = px0 - DIL;
for (int idx = tid; idx < WIN_SZ; idx += 256) {
const int p = idx >> C8_SHIFT, c = idx & MASK;
const int ky = p / WIN_W, kx = p - ky * WIN_W;
const int iy = iy0 + ky * DIL, ix = ix0 + kx;
sWin[ky][kx][c] = (unsigned(iy) < unsigned(h) && unsigned(ix) < unsigned(w))
? __ldg(&x[(size_t(iy) * w + ix) * C8 + c])
: make_uint4(0u, 0u, 0u, 0u);
}
__syncthreads();
const float inv_s = TO_FP8 ? d_scale_pair[1] : 1.0f;
for (int ox = 0; ox < 4; ++ox) {
const int px = px0 + ox;
if (px < w) {
const size_t row_off = (size_t(py) * w + px) * K8;
for (int idx = tid; idx < K8; idx += 256) {
const int tap = idx >> C8_SHIFT, c = idx & MASK;
const int ky = (tap >= 3) + (tap >= 6), kx = tap - ky * 3;
const uint4 v = sWin[ky][ox + kx * DIL][c];
if constexpr (TO_FP8)
static_cast<uint2*>(col_out)[row_off + idx] = cvt_u4_bf16_to_fp8x8(v, inv_s);
else
static_cast<uint4*>(col_out)[row_off + idx] = v;
}
}
}
}
template <int C8_SHIFT, bool TO_FP8>
__global__ void __launch_bounds__(256) dwd_nearest2x_im2col_kernel(
const uint4* __restrict__ x, void* __restrict__ col_out,
const float* __restrict__ d_scale_pair, int in_h, int in_w) {
constexpr int C8 = 1 << C8_SHIFT;
constexpr int MASK = C8 - 1;
constexpr int K8 = 9 * C8;
const int oh = in_h * 2, ow = in_w * 2;
const int px = blockIdx.x, py = blockIdx.y;
const size_t row_off = (size_t(py) * ow + px) * K8;
const float inv_s = TO_FP8 ? d_scale_pair[1] : 1.0f;
for (int idx = threadIdx.x; idx < K8; idx += 256) {
const int tap = idx >> C8_SHIFT, ch = idx & MASK;
const int ky = (tap >= 3) + (tap >= 6), kx = tap - ky * 3;
const int iy = py + ky - 1, ix = px + kx - 1;
const uint4 v = (unsigned(iy) < unsigned(oh) && unsigned(ix) < unsigned(ow))
? __ldg(&x[(size_t(iy >> 1) * in_w + (ix >> 1)) * C8 + ch])
: make_uint4(0u, 0u, 0u, 0u);
if constexpr (TO_FP8)
static_cast<uint2*>(col_out)[row_off + idx] = cvt_u4_bf16_to_fp8x8(v, inv_s);
else
static_cast<uint4*>(col_out)[row_off + idx] = v;
}
}
__global__ void __launch_bounds__(256) dwd_bias_silu_film_1d_kernel(
uint4* __restrict__ x, const uint4* __restrict__ bias,
const uint4* __restrict__ film_sb, int total_u4, int c8) {
const int idx = blockIdx.x * 256 + threadIdx.x;
if (idx >= total_u4) return;
const int c = idx % c8;
uint4 vx = x[idx];
const uint4 vb = __ldg(&bias[c]);
auto* px2 = reinterpret_cast<bf162*>(&vx);
const auto* pb2 = reinterpret_cast<const bf162*>(&vb);
if (film_sb) {
const uint4 vs = __ldg(&film_sb[c]), vfb = __ldg(&film_sb[c + c8]);
const auto* ps2 = reinterpret_cast<const bf162*>(&vs), *pfb2 = reinterpret_cast<const bf162*>(&vfb);
#pragma unroll
for (int j = 0; j < 4; ++j) {
const float2 fx = __bfloat1622float2(__hadd2(px2[j], pb2[j]));
const float2 fs = __bfloat1622float2(ps2[j]), fb = __bfloat1622float2(pfb2[j]);
px2[j] = __floats2bfloat162_rn(fast_silu(fx.x) * (1.0f + fs.x) + fb.x, fast_silu(fx.y) * (1.0f + fs.y) + fb.y);
}
} else {
#pragma unroll
for (int j = 0; j < 4; ++j) {
const float2 fx = __bfloat1622float2(__hadd2(px2[j], pb2[j]));
px2[j] = __floats2bfloat162_rn(fast_silu(fx.x), fast_silu(fx.y));
}
}
x[idx] = vx;
}
__global__ void __launch_bounds__(256) dwd_bias_res_scale_1d_kernel(
uint4* __restrict__ x, const uint4* __restrict__ h2,
const uint4* __restrict__ bias, float scale, int total_u4, int c8) {
const int idx = blockIdx.x * 256 + threadIdx.x;
if (idx >= total_u4) return;
uint4 vx = x[idx];
const uint4 vh = __ldg(&h2[idx]), vb = __ldg(&bias[idx % c8]);
auto* px2 = reinterpret_cast<bf162*>(&vx);
const auto* ph2 = reinterpret_cast<const bf162*>(&vh), *pb2 = reinterpret_cast<const bf162*>(&vb);
#pragma unroll
for (int j = 0; j < 4; ++j) {
const float2 fx = __bfloat1622float2(px2[j]), fv = __bfloat1622float2(__hadd2(ph2[j], pb2[j]));
px2[j] = __floats2bfloat162_rn(fx.x + scale * fv.x, fx.y + scale * fv.y);
}
x[idx] = vx;
}
__device__ __forceinline__ float sample_z0_bilinear(
const float* __restrict__ z0, int zh, int zw, float fy, float fx, int ch) {
fy = fminf(fmaxf(fy, 0.0f), float(zh - 1));
fx = fminf(fmaxf(fx, 0.0f), float(zw - 1));
const int y0 = int(floorf(fy)), x0 = int(floorf(fx));
const int y1 = min(y0 + 1, zh - 1), x1 = min(x0 + 1, zw - 1);
const float wy = fy - float(y0), wx = fx - float(x0);
const float v00 = z0[(size_t(y0) * zw + x0) * 4 + ch], v01 = z0[(size_t(y0) * zw + x1) * 4 + ch];
const float v10 = z0[(size_t(y1) * zw + x0) * 4 + ch], v11 = z0[(size_t(y1) * zw + x1) * 4 + ch];
return (v00 * (1.f - wx) + v01 * wx) * (1.f - wy) + (v10 * (1.f - wx) + v11 * wx) * wy;
}
__global__ void __launch_bounds__(256) dwd_bilinear_z0_kernel(
const float* __restrict__ z0, bf16* __restrict__ z_up,
int zh, int zw, int oh, int ow, float inv_scale) {
const int p = blockIdx.x * 256 + threadIdx.x;
if (p >= oh * ow) return;
const int py = p / ow, px = p - py * ow;
const float fy = (float(py) + 0.5f) * inv_scale - 0.5f, fx = (float(px) + 0.5f) * inv_scale - 0.5f;
bf16* dst = z_up + size_t(p) * 4;
#pragma unroll
for (int c = 0; c < 4; ++c) dst[c] = __float2bfloat16_rn(sample_z0_bilinear(z0, zh, zw, fy, fx, c));
}
__global__ void __launch_bounds__(256) dwd_add_up_bias_and_lat_conv_tiled_kernel(
bf16* __restrict__ x, const bf16* __restrict__ up_bias,
const bf16* __restrict__ z_up, const bf16* __restrict__ lat_w, const bf16* __restrict__ lat_b,
int oh, int ow, int oc) {
constexpr int TH = 8, TW = 16;
__shared__ float sZ[TH + 2][TW + 2][4];
const int tx0 = blockIdx.x * TW, ty0 = blockIdx.y * TH, tid = threadIdx.x;
for (int idx = tid; idx < (TH + 2) * (TW + 2); idx += 256) {
const int hy = idx / (TW + 2), hx = idx - hy * (TW + 2);
const int iy = ty0 + hy - 1, ix = tx0 + hx - 1;
if (unsigned(iy) < unsigned(oh) && unsigned(ix) < unsigned(ow)) {
const bf16* zp = z_up + (size_t(iy) * ow + ix) * 4;
#pragma unroll
for (int c = 0; c < 4; ++c) sZ[hy][hx][c] = __bfloat162float(__ldg(&zp[c]));
} else {
#pragma unroll
for (int c = 0; c < 4; ++c) sZ[hy][hx][c] = 0.0f;
}
}
__syncthreads();
const int total = TH * TW * oc;
for (int idx = tid; idx < total; idx += 256) {
const int c = idx % oc;
const int p = idx / oc;
const int dy = p / TW, dx = p - dy * TW;
const int py = ty0 + dy, px = tx0 + dx;
if (py < oh && px < ow) {
const size_t out_idx = (size_t(py) * ow + px) * oc + c;
const float upv = __bfloat162float(x[out_idx]) + __bfloat162float(__ldg(&up_bias[c]));
float acc = __bfloat162float(__ldg(&lat_b[c]));
const bf16* wt = lat_w + size_t(c) * 36;
#pragma unroll
for (int ky = 0; ky < 3; ++ky) {
#pragma unroll
for (int kx = 0; kx < 3; ++kx) {
const int w0 = (ky * 3 + kx) * 4;
acc += sZ[dy + ky][dx + kx][0] * __bfloat162float(__ldg(&wt[w0 + 0]))
+ sZ[dy + ky][dx + kx][1] * __bfloat162float(__ldg(&wt[w0 + 1]))
+ sZ[dy + ky][dx + kx][2] * __bfloat162float(__ldg(&wt[w0 + 2]))
+ sZ[dy + ky][dx + kx][3] * __bfloat162float(__ldg(&wt[w0 + 3]));
}
}
x[out_idx] = __float2bfloat16_rn(upv + acc);
}
}
}
__global__ void __launch_bounds__(256) dwd_haar_idwt_to_rgb_u8_kernel(
const bf16* __restrict__ haar_p16, const bf16* __restrict__ haar_b16,
const float* __restrict__ z0, const float* __restrict__ rgb_w, const float* __restrict__ rgb_b,
uint8_t* __restrict__ out_rgb, int zh, int zw, int hh, int hw) {
const int p = blockIdx.x * 256 + threadIdx.x;
if (p >= hh * hw) return;
const int py = p / hw, px = p - py * hw, img_w = hw * 2;
const float fy = (float(py) + 0.5f) * 0.25f - 0.5f, fx = (float(px) + 0.5f) * 0.25f - 0.5f;
float zs[4];
#pragma unroll
for (int c = 0; c < 4; ++c) zs[c] = sample_z0_bilinear(z0, zh, zw, fy, fx, c);
const bf16* hp = haar_p16 + size_t(p) * 16;
#pragma unroll
for (int c = 0; c < 3; ++c) {
const float base = rgb_b[c] + rgb_w[c * 4 + 0] * zs[0] + rgb_w[c * 4 + 1] * zs[1]
+ rgb_w[c * 4 + 2] * zs[2] + rgb_w[c * 4 + 3] * zs[3];
const float ll = __bfloat162float(hp[0 + c]) + __bfloat162float(haar_b16[0 + c]) + 2.0f * base;
const float lh = __bfloat162float(hp[3 + c]) + __bfloat162float(haar_b16[3 + c]);
const float hl = __bfloat162float(hp[6 + c]) + __bfloat162float(haar_b16[6 + c]);
const float hh_v = __bfloat162float(hp[9 + c]) + __bfloat162float(haar_b16[9 + c]);
auto to_u8 = [](float v) -> uint8_t { return uint8_t(rintf((fminf(fmaxf(v, -1.0f), 1.0f) + 1.0f) * 127.5f)); };
const int y0 = py * 2, x0 = px * 2;
out_rgb[(size_t(y0) * img_w + x0) * 3 + c] = to_u8((ll + lh + hl + hh_v) * 0.5f);
out_rgb[(size_t(y0) * img_w + x0 + 1) * 3 + c] = to_u8((ll - lh + hl - hh_v) * 0.5f);
out_rgb[(size_t(y0 + 1) * img_w + x0) * 3 + c] = to_u8((ll + lh - hl - hh_v) * 0.5f);
out_rgb[(size_t(y0 + 1) * img_w + x0 + 1) * 3 + c] = to_u8((ll - lh - hl + hh_v) * 0.5f);
}
}
static std::vector<uint16_t> permute_conv_oihw_to_ohwi(const sd15::TensorView& tv, int pad_cout = 0) {
const int co = int(tv.shape[0]), ci = int(tv.shape[1]), kh = int(tv.shape[2]), kw = int(tv.shape[3]);
const int co_out = pad_cout > co ? pad_cout : co;
std::vector<uint16_t> dst(size_t(co_out) * kh * kw * ci, 0);
const auto* src = reinterpret_cast<const uint16_t*>(tv.data);
for (int o = 0; o < co; ++o)
for (int i = 0; i < ci; ++i)
for (int y = 0; y < kh; ++y)
for (int x = 0; x < kw; ++x)
dst[((size_t(o) * kh + y) * kw + x) * ci + i] = src[((size_t(o) * ci + i) * kh + y) * kw + x];
return dst;
}
class HyperDwdHead {
struct DualW { void* bf16_w = nullptr; void* fp8_w = nullptr; float* fp8_sc = nullptr; };
struct ResW { DualW c1, c2; void *c1_b = nullptr, *c2_b = nullptr, *fm_w = nullptr, *fm_b = nullptr; float res_scale = 0.2f; };
void *norm_up2_w_ = nullptr, *norm_up3_w_ = nullptr, *lat_in_w_ = nullptr, *lat_in_b_ = nullptr;
void *fuse_b_ = nullptr, *lat_rgb_w_ = nullptr, *lat_rgb_b_ = nullptr;
DualW fuse_w_{}, up128_w_{}, up256_w_{}, to_haar_w_{};
ResW s64_[2]{}, s128_[2]{}, s256_[2]{};
void *up128_b_ = nullptr, *lat128_w_ = nullptr, *lat128_b_ = nullptr;
void *up256_b_ = nullptr, *lat256_w_ = nullptr, *lat256_b_ = nullptr, *to_haar_b_ = nullptr;
HyperArena scratch_;
void *d_buf_fuse_ = nullptr, *d_x64_ = nullptr, *d_x128_ = nullptr, *d_x256_ = nullptr;
void *d_tmp_ = nullptr, *d_tmp2_ = nullptr, *d_col_ = nullptr, *d_haar_ = nullptr;
void *d_film_ = nullptr, *d_lt_ws_ = nullptr;
uint32_t* d_amax_u32_ = nullptr;
float* d_act_scale_ = nullptr; // [2]: {dequant_scale, quant_inv_scale}
int cap_h_ = 0, cap_w_ = 0;
bool use_fp8_ = false;
cublasLtHandle_t lt_ = nullptr;
std::vector<void*> weight_allocs_;
void compute_act_fp8_scale(const void* x_bf16, int n_u4, cudaStream_t stream) {
cudaMemsetAsync(d_amax_u32_, 0, sizeof(uint32_t), stream);
const int blocks = std::min(128, (n_u4 + 255) / 256);
dwd_bf16_amax_kernel<<<blocks, 256, 0, stream>>>(static_cast<const uint4*>(x_bf16), d_amax_u32_, n_u4);
dwd_finalize_fp8_scale_kernel<<<1, 1, 0, stream>>>(d_amax_u32_, d_act_scale_);
}
template <bool TO_FP8>
void launch_im2col(const void* x, void* col, int h, int w, int ch, int dil, cudaStream_t stream) {
dim3 grid((w + 3) / 4, h);
if (ch == 256) {
if (dil == 1) dwd_im2col_strip4_kernel<5, 1, TO_FP8><<<grid, 256, 0, stream>>>(static_cast<const uint4*>(x), col, d_act_scale_, h, w);
else dwd_im2col_strip4_kernel<5, 2, TO_FP8><<<grid, 256, 0, stream>>>(static_cast<const uint4*>(x), col, d_act_scale_, h, w);
} else if (ch == 128) {
dwd_im2col_strip4_kernel<4, 1, TO_FP8><<<grid, 256, 0, stream>>>(static_cast<const uint4*>(x), col, d_act_scale_, h, w);
} else {
dwd_im2col_strip4_kernel<3, 1, TO_FP8><<<grid, 256, 0, stream>>>(static_cast<const uint4*>(x), col, d_act_scale_, h, w);
}
}
public:
~HyperDwdHead() { for (void* p : weight_allocs_) cudaFree(p); }
bool fp8_enabled() const { return use_fp8_; }
void load(const std::string& path, cublasLtHandle_t lt, cudaStream_t stream) {
lt_ = lt;
use_fp8_ = (env_int("HYPER_DWD_FP8", 1) != 0);
sd15::SafeTensorsFile sf(path);
auto up_buf = [&](const void* src, size_t nbytes) {
void* p = nullptr; cuda_check(cudaMalloc(&p, align_up(nbytes)), "DWD cudaMalloc");
weight_allocs_.push_back(p);
cudaMemcpyAsync(p, src, nbytes, cudaMemcpyHostToDevice, stream);
return p;
};
auto up_raw = [&](const std::string& k) { const auto& tv = sf.get(k); return up_buf(tv.data, tv.nbytes); };
auto up_dual_vec = [&](const std::vector<uint16_t>& v) {
DualW dw{};
dw.bf16_w = up_buf(v.data(), v.size() * 2);
if (use_fp8_) {
float mx = 1e-6f;
for (uint16_t u : v) mx = std::max(mx, std::fabs(bf16_to_f32_host(u)));
const float sc = mx / 448.0f, inv = 448.0f / mx;
std::vector<uint8_t> q(v.size());
for (size_t i = 0; i < v.size(); ++i) q[i] = f32_to_e4m3_host(bf16_to_f32_host(v[i]) * inv);
dw.fp8_w = up_buf(q.data(), q.size());
dw.fp8_sc = static_cast<float*>(up_buf(&sc, sizeof(float)));
}
return dw;
};
auto up_dual_raw = [&](const std::string& k) {
const auto& tv = sf.get(k);
std::vector<uint16_t> v(tv.numel());
std::memcpy(v.data(), tv.data, tv.nbytes);
return up_dual_vec(v);
};
auto up_dual_conv = [&](const std::string& k, int pad_co = 0) {
return up_dual_vec(permute_conv_oihw_to_ohwi(sf.get(k), pad_co));
};
auto up_conv_bf16 = [&](const std::string& k) {
auto v = permute_conv_oihw_to_ohwi(sf.get(k), 0);
return up_buf(v.data(), v.size() * 2);
};
auto up_bias_pad = [&](const std::string& k, int pad_co) {
const auto& tv = sf.get(k); std::vector<uint16_t> v(pad_co, 0);
std::memcpy(v.data(), tv.data, tv.nbytes); return up_buf(v.data(), v.size() * 2);
};
norm_up2_w_ = up_raw("norm_up2.weight"); norm_up3_w_ = up_raw("norm_up3.weight");
lat_in_w_   = up_conv_bf16("lat_in.weight"); lat_in_b_ = up_raw("lat_in.bias");
fuse_w_     = up_dual_raw("fuse.weight"); fuse_b_ = up_raw("fuse.bias");
{
const auto &rw = sf.get("lat_to_rgb.weight"), &rb = sf.get("lat_to_rgb.bias");
std::vector<float> fw(12), fb(3);
const auto* sw = reinterpret_cast<const uint16_t*>(rw.data), *sb = reinterpret_cast<const uint16_t*>(rb.data);
for (int i = 0; i < 12; ++i) fw[i] = bf16_to_f32_host(sw[i]);
for (int i = 0; i < 3; ++i) fb[i] = bf16_to_f32_host(sb[i]);
lat_rgb_w_ = up_buf(fw.data(), 12 * 4); lat_rgb_b_ = up_buf(fb.data(), 3 * 4);
}
auto load_res = [&](const std::string& pfx, ResW& r, bool has_film) {
r.c1 = up_dual_conv(pfx + ".conv1.weight"); r.c1_b = up_raw(pfx + ".conv1.bias");
r.c2 = up_dual_conv(pfx + ".conv2.weight"); r.c2_b = up_raw(pfx + ".conv2.bias");
if (has_film) { r.fm_w = up_raw(pfx + ".film.1.weight"); r.fm_b = up_raw(pfx + ".film.1.bias"); }
r.res_scale = bf16_to_f32_host(*reinterpret_cast<const uint16_t*>(sf.get(pfx + ".res_scale").data));
};
load_res("s64.0",  s64_[0],  true);  load_res("s64.1",  s64_[1],  true);
load_res("s128.0", s128_[0], true);  load_res("s128.1", s128_[1], true);
load_res("s256.0", s256_[0], false); load_res("s256.1", s256_[1], false);
up128_w_ = up_dual_conv("up128.conv.weight"); up128_b_ = up_raw("up128.conv.bias");
lat128_w_ = up_conv_bf16("lat128.weight"); lat128_b_ = up_raw("lat128.bias");
up256_w_ = up_dual_conv("up256.conv.weight"); up256_b_ = up_raw("up256.conv.bias");
lat256_w_ = up_conv_bf16("lat256.weight"); lat256_b_ = up_raw("lat256.bias");
to_haar_w_ = up_dual_conv("to_haar.weight", 16); to_haar_b_ = up_bias_pad("to_haar.bias", 16);
cudaStreamSynchronize(stream);
}
void ensure_scratch(int h, int w) {
if (h == cap_h_ && w == cap_w_) return;
const size_t n64 = size_t(h / 8) * (w / 8), n128 = size_t(h / 4) * (w / 4), n256 = size_t(h / 2) * (w / 2);
const size_t b_fuse = align_up(n64 * 1024 * 2), b_x64 = align_up(n64 * 256 * 2);
const size_t b_x128 = align_up(n128 * 128 * 2), b_x256 = align_up(n256 * 64 * 2);
const size_t b_act = align_up(std::max({n64 * 256, n128 * 128, n256 * 64}) * 2);
const size_t b_col = align_up(std::max({n64 * 256 * 9, n128 * 256 * 9, n256 * 128 * 9}) * 2);
const size_t b_haar = align_up(n256 * 16 * 2), b_film = align_up(512 * 2), b_ws = align_up(4 * 1024 * 1024);
scratch_.reserve(b_fuse + b_x64 + b_x128 + b_x256 + 2 * b_act + b_col + b_haar + b_film + b_ws + 1024);
d_buf_fuse_ = scratch_.alloc(b_fuse); d_x64_ = scratch_.alloc(b_x64);
d_x128_ = scratch_.alloc(b_x128); d_x256_ = scratch_.alloc(b_x256);
d_tmp_ = scratch_.alloc(b_act); d_tmp2_ = scratch_.alloc(b_act);
d_col_ = scratch_.alloc(b_col); d_haar_ = scratch_.alloc(b_haar);
d_film_ = scratch_.alloc(b_film); d_lt_ws_ = scratch_.alloc(b_ws);
d_amax_u32_ = scratch_.alloc<uint32_t>(sizeof(uint32_t));
d_act_scale_ = scratch_.alloc<float>(2 * sizeof(float));
cap_h_ = h; cap_w_ = w;
}
void forward(const bf16* h2_nhwc, const bf16* h3_nhwc, const float* z0_nhwc_f32,
const bf16* emb_bf16, uint8_t* out_rgb_u8,
int img_h, int img_w, cudaStream_t stream) {
ensure_scratch(img_h, img_w);
const int h64 = img_h / 8, w64 = img_w / 8, n64 = h64 * w64;
const int h128 = img_h / 4, w128 = img_w / 4, n128 = h128 * w128;
const int h256 = img_h / 2, w256 = img_w / 2, n256 = h256 * w256;
constexpr size_t ws_bytes = 4 * 1024 * 1024;
auto gemm_col = [&](const DualW& dw, void* out, int M, int N, int K) {
if (use_fp8_)
lt_gemm_fp8_cached(lt_, d_col_, d_act_scale_, dw.fp8_w, dw.fp8_sc, out, M, N, K, d_lt_ws_, ws_bytes, stream);
else
lt_gemm_cached(lt_, CUDA_R_16BF, d_col_, dw.bf16_w, out, M, N, K, d_lt_ws_, ws_bytes, stream);
};
dwd_prep_input_kernel<<<n64, 128, 0, stream>>>(
reinterpret_cast<const uint4*>(h2_nhwc), static_cast<const uint4*>(norm_up2_w_),
reinterpret_cast<const uint4*>(h3_nhwc), static_cast<const uint4*>(norm_up3_w_),
z0_nhwc_f32, static_cast<const bf16*>(lat_in_w_), static_cast<const bf16*>(lat_in_b_),
static_cast<uint4*>(d_buf_fuse_), h64, w64);
if (use_fp8_) {
const int n_u4 = n64 * 128;
compute_act_fp8_scale(d_buf_fuse_, n_u4, stream);
dwd_quant_linear_fp8_kernel<<<(n_u4 + 255) / 256, 256, 0, stream>>>(
static_cast<const uint4*>(d_buf_fuse_), static_cast<uint2*>(d_col_), d_act_scale_, n_u4);
gemm_col(fuse_w_, d_x64_, n64, 256, 1024);
} else {
lt_gemm_cached(lt_, CUDA_R_16BF, d_buf_fuse_, fuse_w_.bf16_w, d_x64_, n64, 256, 1024, d_lt_ws_, ws_bytes, stream);
}
{
const int tot_u4 = n64 * (256 >> 3);
add_bias_1d_u4_kernel<<<(tot_u4 + 255) / 256, 256, 0, stream>>>(
static_cast<uint4*>(d_x64_), static_cast<const uint4*>(fuse_b_), tot_u4, 256 >> 3);
}
auto run_res = [&](void* x, const ResW& r, int hh, int ww, int ch, int dil) {
const int rows = hh * ww, c8 = ch >> 3, total_u4 = rows * c8;
if (r.fm_w) {
dwd_film_gemv_kernel<<<(2 * ch + 3) / 4, dim3(32, 4), 0, stream>>>(
reinterpret_cast<const uint4*>(emb_bf16), static_cast<const uint4*>(r.fm_w),
static_cast<const bf16*>(r.fm_b), static_cast<bf16*>(d_film_), 2 * ch);
}
if (use_fp8_) {
compute_act_fp8_scale(x, total_u4, stream);
launch_im2col<true>(x, d_col_, hh, ww, ch, dil, stream);
} else {
launch_im2col<false>(x, d_col_, hh, ww, ch, dil, stream);
}
gemm_col(r.c1, d_tmp_, rows, ch, ch * 9);
dwd_bias_silu_film_1d_kernel<<<(total_u4 + 255) / 256, 256, 0, stream>>>(
static_cast<uint4*>(d_tmp_), static_cast<const uint4*>(r.c1_b),
r.fm_w ? static_cast<const uint4*>(d_film_) : nullptr, total_u4, c8);
if (use_fp8_) {
compute_act_fp8_scale(d_tmp_, total_u4, stream);
launch_im2col<true>(d_tmp_, d_col_, hh, ww, ch, 1, stream);
} else {
launch_im2col<false>(d_tmp_, d_col_, hh, ww, ch, 1, stream);
}
gemm_col(r.c2, d_tmp2_, rows, ch, ch * 9);
dwd_bias_res_scale_1d_kernel<<<(total_u4 + 255) / 256, 256, 0, stream>>>(
static_cast<uint4*>(x), static_cast<const uint4*>(d_tmp2_),
static_cast<const uint4*>(r.c2_b), r.res_scale, total_u4, c8);
};
run_res(d_x64_, s64_[0], h64, w64, 256, 1);
run_res(d_x64_, s64_[1], h64, w64, 256, 2);
if (use_fp8_) {
compute_act_fp8_scale(d_x64_, n64 * 32, stream);
dwd_nearest2x_im2col_kernel<5, true><<<dim3(w128, h128), 256, 0, stream>>>(
static_cast<const uint4*>(d_x64_), d_col_, d_act_scale_, h64, w64);
} else {
dwd_nearest2x_im2col_kernel<5, false><<<dim3(w128, h128), 256, 0, stream>>>(
static_cast<const uint4*>(d_x64_), d_col_, nullptr, h64, w64);
}
gemm_col(up128_w_, d_x128_, n128, 128, 256 * 9);
dwd_bilinear_z0_kernel<<<(n128 + 255) / 256, 256, 0, stream>>>(
z0_nhwc_f32, static_cast<bf16*>(d_tmp_), h64, w64, h128, w128, 0.5f);
dwd_add_up_bias_and_lat_conv_tiled_kernel<<<dim3((w128 + 15) / 16, (h128 + 7) / 8), 256, 0, stream>>>(
static_cast<bf16*>(d_x128_), static_cast<const bf16*>(up128_b_),
static_cast<const bf16*>(d_tmp_), static_cast<const bf16*>(lat128_w_), static_cast<const bf16*>(lat128_b_),
h128, w128, 128);
run_res(d_x128_, s128_[0], h128, w128, 128, 1);
run_res(d_x128_, s128_[1], h128, w128, 128, 1);
if (use_fp8_) {
compute_act_fp8_scale(d_x128_, n128 * 16, stream);
dwd_nearest2x_im2col_kernel<4, true><<<dim3(w256, h256), 256, 0, stream>>>(
static_cast<const uint4*>(d_x128_), d_col_, d_act_scale_, h128, w128);
} else {
dwd_nearest2x_im2col_kernel<4, false><<<dim3(w256, h256), 256, 0, stream>>>(
static_cast<const uint4*>(d_x128_), d_col_, nullptr, h128, w128);
}
gemm_col(up256_w_, d_x256_, n256, 64, 128 * 9);
dwd_bilinear_z0_kernel<<<(n256 + 255) / 256, 256, 0, stream>>>(
z0_nhwc_f32, static_cast<bf16*>(d_tmp_), h64, w64, h256, w256, 0.25f);
dwd_add_up_bias_and_lat_conv_tiled_kernel<<<dim3((w256 + 15) / 16, (h256 + 7) / 8), 256, 0, stream>>>(
static_cast<bf16*>(d_x256_), static_cast<const bf16*>(up256_b_),
static_cast<const bf16*>(d_tmp_), static_cast<const bf16*>(lat256_w_), static_cast<const bf16*>(lat256_b_),
h256, w256, 64);
run_res(d_x256_, s256_[0], h256, w256, 64, 1);
run_res(d_x256_, s256_[1], h256, w256, 64, 1);
launch_im2col<false>(d_x256_, d_col_, h256, w256, 64, 1, stream);
lt_gemm_cached(lt_, CUDA_R_16BF, d_col_, to_haar_w_.bf16_w, d_haar_, n256, 16, 64 * 9, d_lt_ws_, ws_bytes, stream);
dwd_haar_idwt_to_rgb_u8_kernel<<<(n256 + 255) / 256, 256, 0, stream>>>(
static_cast<const bf16*>(d_haar_), static_cast<const bf16*>(to_haar_b_),
z0_nhwc_f32, static_cast<const float*>(lat_rgb_w_), static_cast<const float*>(lat_rgb_b_),
out_rgb_u8, h64, w64, h256, w256);
}
};
} // namespace detail
class HyperEngine {
// Immutable per engine: graph baking and replay must omit the same GEMM slots.
const int implicit_wide64_ = detail::env_int("HYPER_TEST7_WIDE64",0);
const int implicit_producers_ = detail::env_int("HYPER_IMPLICIT_PRODUCERS",8);
const int implicit_tile_ = detail::env_int("HYPER_IMPLICIT",0);
const int implicit_widths_ = detail::env_int("HYPER_IMPLICIT_WIDTHS",1);
const int implicit_convs_ = detail::env_int("HYPER_IMPLICIT_CONVS",3);
struct QLayer {
uint8_t *w7=nullptr, *sw7=nullptr;
uint8_t *w = nullptr, *sw = nullptr;
bf16 *gain = nullptr, *bias = nullptr;
int n = 0, np = 0, k = 0, stride = 1;
uint32_t sign = 0;
};
struct NormW { bf16 *w = nullptr, *b = nullptr; };
std::string root_;
cudaStream_t stream_ = nullptr;
cublasLtHandle_t lt_ = nullptr;
sd15::ClipTokenizer tokenizer_;
detail::HyperClipEncoder clip_;
detail::HyperDwdHead dwd_;
std::unordered_map<std::string, QLayer> layers_;
std::unordered_map<std::string, NormW> norms_;
std::vector<std::string> residuals_, transformers_;
std::vector<size_t> res_time_off_;
std::vector<float> alphas_cumprod_;
std::vector<void*> weight_allocs_;
bf16 *d_blank_emb_ = nullptr, *d_ctx_bf16_ = nullptr, *d_times_ = nullptr;
void* d_imm_ws_ = nullptr;
DeviceStepControl* d_ctrl_ = nullptr;
bf16 *d_kv_k_[16]{}, *d_kv_v_[16]{};
std::string cached_prompt_, cached_neg_;
bool cached_guided_ = false;
int kv_batch_ = 0;
std::vector<int> cached_timesteps_;
HyperArena arena_;
int arena_h_ = 0, arena_w_ = 0;
bf16 *d_z_ = nullptr, *d_z_next_ = nullptr, *d_z2_ = nullptr, *d_eps4_ = nullptr, *d_cfg_delta_ = nullptr;
float* d_z0_f32_ = nullptr;
uint8_t *d_rgb_ = nullptr, *h_rgb_ = nullptr;
bf16 *d_buf_a_ = nullptr, *d_buf_b_ = nullptr, *d_cat_ = nullptr, *d_up_ = nullptr;
bf16 *d_gemm_y0_ = nullptr, *d_trans_y_ = nullptr;
bf16 *d_attn_q_ = nullptr, *d_attn_k_ = nullptr, *d_attn_v_ = nullptr, *d_attn_o_ = nullptr;
bf16 *d_h2_ = nullptr, *d_h3_ = nullptr, *d_dc_trunk_ = nullptr, *d_tome_buf_ = nullptr, *d_skip_[12]{};
uint8_t* d_tome_choice_ = nullptr;
uint8_t *d_pk_[3]{}, *d_sf_[3]{};
float* d_stats_ = nullptr;
void* d_gemm_ws_ = nullptr;
size_t gemm_ws_bytes_ = 0;
static constexpr size_t kMaxBakedSlots = 1400;
uint8_t* d_params_pool_ = nullptr;
std::vector<BakedHyperGemm> baked_full_b2_, baked_full_b1_, baked_full_b2_late_, baked_full_b1_late_, baked_dc_main_, baked_last_b1_;
cudaGraph_t graph_ = nullptr;
cudaGraphExec_t graph_exec_ = nullptr;
int graph_h_ = 0, graph_w_ = 0, graph_steps_ = 0, graph_dc_branch_ = 1, graph_dc_int_ = 2, graph_cfg_steps_ = 0, graph_tome_ = 0, graph_tome_late_ = -1, graph_tome_late_steps_ = 2, graph_cfg_cache_ = 1;
bool graph_guided_ = false;
ScheduleMode graph_mode_ = ScheduleMode::DeepCache4Step;
void destroy_graph() {
if (graph_exec_) { cudaGraphExecDestroy(graph_exec_); graph_exec_ = nullptr; }
if (graph_) { cudaGraphDestroy(graph_); graph_ = nullptr; }
graph_h_ = graph_w_ = graph_steps_ = 0;
}
void init_lcm_schedule() {
const int T = 1000;
const double b0 = std::sqrt(0.00085), b1 = std::sqrt(0.012);
alphas_cumprod_.resize(T);
double prod = 1.0;
for (int t = 0; t < T; ++t) {
const double bt = b0 + (b1 - b0) * (double(t) / double(T - 1));
prod *= (1.0 - bt * bt);
alphas_cumprod_[t] = float(prod);
}
}
std::vector<int> make_lcm_timesteps(int steps) const {
std::vector<int> origin(50), ts(steps);
for (int i = 0; i < 50; ++i) origin[i] = (50 - i) * 20 - 1;
for (int i = 0; i < steps; ++i) ts[i] = origin[int(std::floor(double(i) * 50.0 / double(steps)))];
return ts;
}
void load_unet(const std::string& unet_dir) {
residuals_.clear(); transformers_.clear();
auto stage = [&](const std::string& p, int count, bool attn) {
for (int i = 0; i < count; ++i) {
residuals_.push_back(p + ".resnets." + std::to_string(i));
if (attn) transformers_.push_back(p + ".attentions." + std::to_string(i));
}
};
for (int i = 0; i < 4; ++i) stage("down_blocks." + std::to_string(i), 2, i < 3);
stage("mid_block", 2, false);
transformers_.push_back("mid_block.attentions.0");
for (int i = 0; i < 4; ++i) stage("up_blocks." + std::to_string(i), 3, i > 0);
sd15::SafeTensorsFile sf(unet_dir + "/model.safetensors");
auto alloc_w = [&](size_t bytes) {
void* p = nullptr; cuda_check(cudaMalloc(&p, align_up(bytes)), "cudaMalloc unet weight");
weight_allocs_.push_back(p); return p;
};
uint16_t H32_bf[32][32];
for (int r = 0; r < 32; ++r)
for (int c = 0; c < 32; ++c)
H32_bf[r][c] = detail::f32_to_bf16_host((std::popcount(unsigned(r & c)) & 1) ? -0.1767578125f : 0.1767578125f);
std::vector<std::string> q_names, norm_names;
for (const auto& kv : sf.all()) {
const auto& k = kv.first;
if (k.size() > 9 && k.compare(k.size() - 9, 9, ".W_packed") == 0) q_names.push_back(k.substr(0, k.size() - 9));
else if (k.size() > 7 && k.compare(k.size() - 7, 7, ".weight") == 0) norm_names.push_back(k.substr(0, k.size() - 7));
}
if (q_names.size() != 282 || norm_names.size() != 109)
throw std::runtime_error("[HyperSM120] Expected 282 quantized + 109 norm layers in unet/model.safetensors");
uint8_t* d_sw_tmp = nullptr;
size_t sw_tmp_cap = 0;
for (const auto& name : q_names) {
const auto &tw = sf.get(name + ".W_packed"), &tsw = sf.get(name + ".W_scales");
const auto &tg = sf.get(name + ".pre_scale"), &th = sf.get(name + ".B_inv_T");
const bool has_bias = sf.has(name + ".bias");
QLayer L{};
L.n = int(tw.shape[0]); L.k = int(tw.shape[1] * 2); L.np = (L.n + 7) & ~7;
L.stride = (name.find("downsamplers.0.conv") != std::string::npos) ? 2 : 1;
const auto* hptr = reinterpret_cast<const uint16_t*>(th.data);
float left[32], right[32];
for (int r = 0; r < 32; ++r) left[r] = (detail::bf16_to_f32_host(hptr[r * 32]) < 0.0f) ? -1.0f : 1.0f;
for (int c = 0; c < 32; ++c) right[c] = (detail::bf16_to_f32_host(hptr[c]) * left[0] < 0.0f) ? -1.0f : 1.0f;
for (int r = 0; r < 32; ++r)
for (int c = 0; c < 32; ++c)
if (hptr[r * 32 + c] != (H32_bf[r][c] ^ ((left[r] * right[c] < 0.0f) ? 0x8000u : 0u)))
throw std::runtime_error("[HyperSM120] Non-Sylvester B_inv_T at " + name);
L.sign = 0;
for (int c = 0; c < 32; ++c) if (right[c] < 0.0f) L.sign |= (1u << c);
std::vector<uint16_t> eff(L.k);
const auto* gptr = reinterpret_cast<const uint16_t*>(tg.data);
for (int i = 0; i < L.k; ++i) eff[i] = detail::f32_to_bf16_host(detail::bf16_to_f32_host(gptr[i]) * left[i & 31]);
L.gain = static_cast<bf16*>(alloc_w(size_t(L.k) * 2));
cudaMemcpy(L.gain, eff.data(), size_t(L.k) * 2, cudaMemcpyHostToDevice);
const bool is_ff0 = (name.size() >= 14 && name.compare(name.size() - 14, 14, ".ff.net.0.proj") == 0);
std::vector<uint8_t> w_inter, sf_inter, b_inter;
const uint8_t* w_src = tw.data;
const uint8_t* sf_src = tsw.data;
const uint8_t* b_src  = has_bias ? sf.get(name + ".bias").data : nullptr;
const size_t row_bytes = size_t(L.k / 2);
const int k_groups = L.k / 32;
if (is_ff0 && (L.n % 16) == 0) {
const int half = L.n / 2;
const size_t sfb = size_t(k_groups);
w_inter.resize(size_t(L.n) * row_bytes);
sf_inter.resize(size_t(L.n) * sfb);
if (has_bias) b_inter.resize(size_t(L.n) * 2);
for (int blk = 0; blk < half; blk += 8) {
std::memcpy(w_inter.data() + size_t(blk * 2) * row_bytes, w_src + size_t(blk) * row_bytes, 8 * row_bytes);
std::memcpy(w_inter.data() + size_t(blk * 2 + 8) * row_bytes, w_src + size_t(half + blk) * row_bytes, 8 * row_bytes);
std::memcpy(sf_inter.data() + size_t(blk * 2) * sfb, sf_src + size_t(blk) * sfb, 8 * sfb);
std::memcpy(sf_inter.data() + size_t(blk * 2 + 8) * sfb, sf_src + size_t(half + blk) * sfb, 8 * sfb);
if (has_bias) {
std::memcpy(b_inter.data() + size_t(blk * 2) * 2, b_src + size_t(blk) * 2, 16);
std::memcpy(b_inter.data() + size_t(blk * 2 + 8) * 2, b_src + size_t(half + blk) * 2, 16);
}
}
w_src = w_inter.data(); sf_src = sf_inter.data(); b_src = has_bias ? b_inter.data() : nullptr;
}
L.w = static_cast<uint8_t*>(alloc_w(size_t(L.np) * row_bytes));
cudaMemcpyAsync(L.w, w_src, size_t(L.n) * row_bytes, cudaMemcpyHostToDevice, stream_);
if (L.np > L.n) cudaMemsetAsync(L.w + size_t(L.n) * row_bytes, 0, size_t(L.np - L.n) * row_bytes, stream_);
const size_t src_sf_bytes = size_t(L.n) * k_groups;
if (src_sf_bytes > sw_tmp_cap) {
if (d_sw_tmp) cudaFree(d_sw_tmp);
cuda_check(cudaMalloc(&d_sw_tmp, src_sf_bytes), "cudaMalloc sw_tmp");
sw_tmp_cap = src_sf_bytes;
}
cudaMemcpyAsync(d_sw_tmp, sf_src, src_sf_bytes, cudaMemcpyHostToDevice, stream_);
L.sw = static_cast<uint8_t*>(alloc_w(size_t(round_up_128(L.np)) * k_groups));
hyper_swizzle_sfk_u8(d_sw_tmp, L.sw, L.n, k_groups, stream_);
if (implicit_tile_==7 && name.find(".resnets.")!=std::string::npos && L.k%256==0) {
    const int bit=L.n==320?1:L.n==640?2:L.n==1280?4:0;
    const auto suffix=name.substr(name.size()-6);
    const int which=suffix==".conv1"?1:suffix==".conv2"?2:0;
    if ((implicit_widths_ & bit) && (implicit_convs_ & which)) {
        L.w7=static_cast<uint8_t*>(alloc_w(size_t(L.n)*L.k/2));
        L.sw7=static_cast<uint8_t*>(alloc_w(size_t(L.n)*L.k/32));
        const char* cache=std::getenv("HYPER_TEST7_LAYOUT");
        if(cache && *cache){
            if(tw.nbytes!=size_t(L.n)*L.k/2 || tsw.nbytes!=size_t(L.n)*L.k/32)
                throw std::runtime_error("Bad Test 7 source sizes "+name);
            auto data=test7layout::read(std::string(cache)+"/"+name+".t7",L.n,L.k,w_src,sf_src);
            cuda_check(cudaMemcpy(L.w7,data.data(),tw.nbytes,cudaMemcpyHostToDevice),"Test 7 W");
            cuda_check(cudaMemcpy(L.sw7,data.data()+tw.nbytes,tsw.nbytes,cudaMemcpyHostToDevice),"Test 7 scales");
        }
        prepare_implicit7(cache && *cache ? nullptr : L.w,L.sw,L.w7,L.sw7,L.n,L.k,implicit_producers_,stream_);
    }
}
if (has_bias) {
L.bias = static_cast<bf16*>(alloc_w(size_t(L.np) * 2));
cudaMemcpyAsync(L.bias, b_src, size_t(L.n) * 2, cudaMemcpyHostToDevice, stream_);
if (L.np > L.n) cudaMemsetAsync(reinterpret_cast<uint8_t*>(L.bias) + size_t(L.n) * 2, 0, size_t(L.np - L.n) * 2, stream_);
}
layers_.emplace(name, L);
}
if (d_sw_tmp) { cudaStreamSynchronize(stream_); cudaFree(d_sw_tmp); }
res_time_off_.resize(residuals_.size());
size_t col_off = 1280;
for (size_t i = 0; i < residuals_.size(); ++i) {
res_time_off_[i] = col_off;
col_off += layers_.at(residuals_[i] + ".time_emb_proj").n;
}
for (const auto& name : norm_names) {
const auto &tw = sf.get(name + ".weight"), &tb = sf.get(name + ".bias");
const size_t n = tw.numel();
std::vector<uint16_t> bw(n), bb(n);
const auto *sw = reinterpret_cast<const uint16_t*>(tw.data), *sb = reinterpret_cast<const uint16_t*>(tb.data);
for (size_t i = 0; i < n; ++i) {
bw[i] = detail::f32_to_bf16_host(detail::f16_to_f32_host(sw[i]));
bb[i] = detail::f32_to_bf16_host(detail::f16_to_f32_host(sb[i]));
}
NormW nw{static_cast<bf16*>(alloc_w(n * 2)), static_cast<bf16*>(alloc_w(n * 2))};
cudaMemcpy(nw.w, bw.data(), n * 2, cudaMemcpyHostToDevice);
cudaMemcpy(nw.b, bb.data(), n * 2, cudaMemcpyHostToDevice);
norms_.emplace(name, nw);
}
cudaStreamSynchronize(stream_);
d_blank_emb_ = static_cast<bf16*>(alloc_w(77 * 768 * 2));
d_ctx_bf16_ = static_cast<bf16*>(alloc_w(2 * 77 * 768 * 2));
d_times_ = static_cast<bf16*>(alloc_w(50 * 21760 * 2));
d_imm_ws_ = alloc_w(512 * 1024);
d_ctrl_ = static_cast<DeviceStepControl*>(alloc_w(sizeof(DeviceStepControl)));
for (int i = 0; i < 16; ++i) {
const auto& lk = layers_.at(transformers_[i] + ".transformer_blocks.0.attn2.to_k");
d_kv_k_[i] = static_cast<bf16*>(alloc_w(size_t(256) * lk.n * 2));
d_kv_v_[i] = static_cast<bf16*>(alloc_w(size_t(256) * lk.n * 2));
}
}
void ensure_arena(int h, int w) {
if (h == arena_h_ && w == arena_w_) return;
destroy_graph();
if (h_rgb_) { cudaFreeHost(h_rgb_); h_rgb_ = nullptr; }
const int h8 = h / 8, w8 = w / 8, max_b = 2;
const size_t n0 = size_t(h8) * w8, n1 = size_t(h8 / 2) * (w8 / 2);
const size_t n2 = size_t(h8 / 4) * (w8 / 4), n3 = size_t(h8 / 8) * (w8 / 8);
auto pad128 = [](size_t r) { return (r + 127) & ~size_t(127); };
const size_t mp0 = pad128(max_b * n0), mp1 = pad128(max_b * n1);
const size_t mp2 = pad128(max_b * n2), mp3 = pad128(max_b * n3);
const size_t b_z = align_up(n0 * 4 * 2), b_z2 = align_up(max_b * n0 * 4 * 2);
const size_t b_z0 = align_up(n0 * 4 * sizeof(float)), b_rgb = align_up(size_t(h) * w * 3);
const size_t max_act = align_up(std::max({mp0 * 960, mp1 * 1920, mp2 * 2560, mp3 * 2560}) * 2);
const size_t max_gemm = align_up(std::max({mp0 * 2560, mp1 * 5120, mp2 * 10240, mp3 * 10240}) * 2);
const size_t b_up = align_up(std::max({mp0 * 640, mp1 * 1280, mp2 * 1280}) * 2);
const size_t b_attn = align_up(std::max({mp0 * 320, mp1 * 640, mp2 * 1280, mp3 * 1280}) * 2);
const size_t b_h2 = align_up(mp0 * 640 * 2), b_h3 = align_up(pad128(n0) * 320 * 2), b_dc = align_up(mp0 * 320 * 2);
const size_t skip_bytes[12] = {
align_up(mp0 * 320 * 2), align_up(mp0 * 320 * 2), align_up(mp0 * 320 * 2),
align_up(mp1 * 320 * 2), align_up(mp1 * 640 * 2), align_up(mp1 * 640 * 2),
align_up(mp2 * 640 * 2), align_up(mp2 * 1280 * 2), align_up(mp2 * 1280 * 2),
align_up(mp3 * 1280 * 2), align_up(mp3 * 1280 * 2), align_up(mp3 * 1280 * 2)
};
size_t sum_skip = 0; for (int i = 0; i < 12; ++i) sum_skip += skip_bytes[i];
const size_t max_pk = align_up(std::max({mp0 * 8704 / 2, mp1 * 17408 / 2, mp2 * 23040 / 2, mp3 * 23040 / 2}));
const size_t max_sf = align_up(std::max({mp0 * (8704 / 32), mp1 * (17408 / 32), mp2 * (23040 / 32), mp3 * (23040 / 32)}));
const size_t qkv_pk = align_up(std::max({mp0 * 512 / 2, mp1 * 768 / 2, mp2 * 1280 / 2, mp3 * 1280 / 2}));
const size_t qkv_sf = align_up(std::max({mp0 * 16, mp1 * 24, mp2 * 40, mp3 * 40}));
const size_t b_stat = align_up(max_b * 32 * 2 * sizeof(float));
gemm_ws_bytes_ = align_up(256 * 1024);
arena_.reserve(3 * b_z + 2 * b_z2 + b_z0 + b_rgb + 3 * max_act + b_up + max_gemm + 6 * b_attn
+ b_h2 + b_h3 + b_dc + sum_skip + max_pk + max_sf + 2 * (qkv_pk + qkv_sf) + b_stat + gemm_ws_bytes_ + 8192);
d_z_ = arena_.alloc<bf16>(b_z); d_z_next_ = arena_.alloc<bf16>(b_z); d_cfg_delta_ = arena_.alloc<bf16>(b_z);
d_z2_ = arena_.alloc<bf16>(b_z2); d_eps4_ = arena_.alloc<bf16>(b_z2);
d_z0_f32_ = arena_.alloc<float>(b_z0); d_rgb_ = arena_.alloc<uint8_t>(b_rgb);
cuda_check(cudaMallocHost(reinterpret_cast<void**>(&h_rgb_), size_t(h) * w * 3), "cudaMallocHost rgb");
d_buf_a_ = arena_.alloc<bf16>(max_act); d_buf_b_ = arena_.alloc<bf16>(max_act);
d_cat_ = arena_.alloc<bf16>(max_act); d_up_ = arena_.alloc<bf16>(b_up);
d_gemm_y0_ = arena_.alloc<bf16>(max_gemm); d_trans_y_ = arena_.alloc<bf16>(b_attn);
d_attn_q_ = arena_.alloc<bf16>(b_attn); d_attn_k_ = arena_.alloc<bf16>(b_attn);
d_attn_v_ = arena_.alloc<bf16>(b_attn); d_attn_o_ = arena_.alloc<bf16>(b_attn);
d_h2_ = arena_.alloc<bf16>(b_h2); d_h3_ = arena_.alloc<bf16>(b_h3); d_dc_trunk_ = arena_.alloc<bf16>(b_dc);
d_tome_buf_ = arena_.alloc<bf16>(b_attn); d_tome_choice_ = arena_.alloc<uint8_t>(align_up(max_b * n0));
for (int i = 0; i < 12; ++i) d_skip_[i] = arena_.alloc<bf16>(skip_bytes[i]);
d_pk_[0] = arena_.alloc<uint8_t>(max_pk); d_sf_[0] = arena_.alloc<uint8_t>(max_sf);
cudaMemsetAsync(d_pk_[0], 0, max_pk, stream_); cudaMemsetAsync(d_sf_[0], 127, max_sf, stream_);
for (int j = 1; j < 3; ++j) {
d_pk_[j] = arena_.alloc<uint8_t>(qkv_pk); d_sf_[j] = arena_.alloc<uint8_t>(qkv_sf);
cudaMemsetAsync(d_pk_[j], 0, qkv_pk, stream_); cudaMemsetAsync(d_sf_[j], 127, qkv_sf, stream_);
}
d_stats_ = arena_.alloc<float>(b_stat); d_gemm_ws_ = arena_.alloc(gemm_ws_bytes_);
if (!d_params_pool_) {
cuda_check(cudaMalloc(&d_params_pool_, kMaxBakedSlots * hyper_gemm_params_slot_bytes()), "cudaMalloc params_pool");
}
arena_h_ = h; arena_w_ = w;
}
void prepare_times(const std::vector<int>& timesteps) {
if (timesteps == cached_timesteps_) return;
const int S = int(timesteps.size()), mp = round_up_128(S);
std::vector<uint16_t> h_sin(size_t(S) * 320);
for (int s = 0; s < S; ++s) {
const double t = double(timesteps[s]);
for (int i = 0; i < 160; ++i) {
const double arg = t * std::exp(-std::log(10000.0) * double(i) / 160.0);
h_sin[size_t(s) * 320 + i] = detail::f32_to_bf16_host(float(std::cos(arg)));
h_sin[size_t(s) * 320 + 160 + i] = detail::f32_to_bf16_host(float(std::sin(arg)));
}
}
bf16 *d_sin = d_buf_a_, *d_emb = d_buf_b_, *d_act = d_cat_;
cudaMemcpy(d_sin, h_sin.data(), size_t(S) * 320 * 2, cudaMemcpyHostToDevice);
auto run_imm = [&](const std::string& name, const bf16* in, int cin, bf16* out) {
const auto& L = layers_.at(name);
hyper_pack_linear(in, L.gain, L.sign, S, cin, L.k, d_pk_[0], d_sf_[0], stream_);
hyper_gemm_immediate(d_pk_[0], d_sf_[0], L.w, L.sw, L.bias, nullptr, out,
L.bias ? EpilogueMode::Bias : EpilogueMode::Plain, mp, L.np, L.k, d_imm_ws_, 512 * 1024, stream_);
};
run_imm("time_embedding.linear_1", d_sin, 320, d_gemm_y0_);
detail::silu_1d_bf16_kernel<<<(S * 1280 + 255) / 256, 256, 0, stream_>>>(d_gemm_y0_, d_trans_y_, S * 1280);
run_imm("time_embedding.linear_2", d_trans_y_, 1280, d_emb);
detail::silu_1d_bf16_kernel<<<(S * 1280 + 255) / 256, 256, 0, stream_>>>(d_emb, d_act, S * 1280);
constexpr size_t kRowStride = 21760;
auto copy_slice = [&](const bf16* src, int cols, size_t col_off) {
cudaMemcpy2DAsync(reinterpret_cast<uint8_t*>(d_times_) + col_off * 2, kRowStride * 2,
src, size_t(cols) * 2, size_t(cols) * 2, S, cudaMemcpyDeviceToDevice, stream_);
};
copy_slice(d_emb, 1280, 0);
for (size_t i = 0; i < residuals_.size(); ++i) {
const auto& L = layers_.at(residuals_[i] + ".time_emb_proj");
run_imm(residuals_[i] + ".time_emb_proj", d_act, 1280, d_gemm_y0_);
copy_slice(d_gemm_y0_, L.n, res_time_off_[i]);
}
cached_timesteps_ = timesteps;
}
void prepare_kv(int batch_ctx) {
const int rows = batch_ctx * 77, mp = round_up_128(rows);
for (int i = 0; i < 16; ++i) {
const std::string p = transformers_[i] + ".transformer_blocks.0.attn2.";
const auto &lk = layers_.at(p + "to_k"), &lv = layers_.at(p + "to_v");
hyper_pack_linear(d_ctx_bf16_, lk.gain, lk.sign, rows, 768, lk.k, d_pk_[0], d_sf_[0], stream_);
hyper_gemm_immediate(d_pk_[0], d_sf_[0], lk.w, lk.sw, nullptr, nullptr, d_kv_k_[i],
EpilogueMode::Plain, mp, lk.np, lk.k, d_imm_ws_, 512 * 1024, stream_);
hyper_pack_linear(d_ctx_bf16_, lv.gain, lv.sign, rows, 768, lv.k, d_pk_[0], d_sf_[0], stream_);
hyper_gemm_immediate(d_pk_[0], d_sf_[0], lv.w, lv.sw, nullptr, nullptr, d_kv_v_[i],
EpilogueMode::Plain, mp, lv.np, lv.k, d_imm_ws_, 512 * 1024, stream_);
hyper_quant_cross_kv_nvfp4(i, d_kv_k_[i], d_kv_v_[i], batch_ctx, lk.n / 8, stream_);
}
kv_batch_ = batch_ctx;
}
void run_unet_pass(
int batch, int h8, int w8, bool last,
bool dc_write_cache, bool dc_use_cache, int dc_branch, int tome_mode,
const bf16* d_z_in, const bf16* d_time_row, int kv_batch, bf16* d_eps_out,
std::vector<BakedHyperGemm>& plan,
bool bake_mode, std::vector<uint8_t>& h_params_buf, size_t& slot_idx) {
// Both CFG lanes have identical inputs until the first text K/V read.
const bool shared_prefix = batch == 2 && kv_batch == 2 && !dc_use_cache &&
    !dc_write_cache && tome_mode == 0 && h8==64 && w8==64 &&
    detail::env_int("HYPER_SHARE_PREFIX",1)!=0;
if (shared_prefix) batch = 1;
size_t op_cursor = 0;
const size_t slot_bytes = hyper_gemm_params_slot_bytes();
auto emit_gemm = [&](const QLayer& L, const uint8_t* a, const uint8_t* sa,
EpilogueMode ep, const bf16* residual, bf16* y, int rows) {
const int mp = round_up_128(rows);
if (bake_mode) {
if (slot_idx >= kMaxBakedSlots) throw std::runtime_error("[HyperSM120] Exceeded kMaxBakedSlots");
BakedHyperGemm bg{};
hyper_gemm_bake(a, sa, L.w, L.sw, L.bias, residual, y, ep, mp, L.np, L.k,
d_gemm_ws_, gemm_ws_bytes_,
h_params_buf.data() + slot_idx * slot_bytes,
d_params_pool_ + slot_idx * slot_bytes, &bg, stream_);
plan.push_back(bg); ++slot_idx;
} else {
hyper_gemm_launch_baked(plan[op_cursor++], stream_);
}
};
auto run_conv3x3 = [&](const std::string& name, const bf16* in, bf16* out, int hh, int ww, int cin, EpilogueMode ep) {
const auto& L = layers_.at(name);
const int oh = (hh + L.stride - 1) / L.stride, ow = (ww + L.stride - 1) / L.stride;
if (!bake_mode) hyper_pack_conv3x3(in, L.gain, L.sign, batch, hh, ww, cin, L.stride, L.k, d_pk_[0], d_sf_[0], stream_);
emit_gemm(L, d_pk_[0], d_sf_[0], ep, nullptr, out, batch * oh * ow);
};
auto run_linear = [&](const std::string& name, const bf16* in, bf16* out, int rows, int cin, EpilogueMode ep, const bf16* res = nullptr) {
const auto& L = layers_.at(name);
if (!bake_mode) hyper_pack_linear(in, L.gain, L.sign, rows, cin, L.k, d_pk_[0], d_sf_[0], stream_);
emit_gemm(L, d_pk_[0], d_sf_[0], ep, res, out, rows);
};
auto run_concat = [&](const bf16* a, const bf16* b, bf16* out, int rows, int ca, int cb) {
if (bake_mode) return;
const int ca8 = ca >> 3, cb8 = cb >> 3, tot_u4 = rows * (ca8 + cb8);
detail::concat_1d_u4_kernel<<<(tot_u4 + 255) / 256, 256, 0, stream_>>>(
reinterpret_cast<const uint4*>(a), reinterpret_cast<const uint4*>(b), reinterpret_cast<uint4*>(out), tot_u4, ca8, cb8);
};
auto run_res = [&](int r_idx, const bf16* x, bf16* out, int hh, int ww, int cin, int cout) {
const std::string& p = residuals_[r_idx];
const int hw = hh * ww, rows = batch * hw;
const auto &n1 = norms_.at(p + ".norm1"), &n2 = norms_.at(p + ".norm2");
const auto &c1 = layers_.at(p + ".conv1"), &c2 = layers_.at(p + ".conv2");
const bf16* temb_ptr = d_time_row + res_time_off_[r_idx];
const bool shortcut = layers_.count(p + ".conv_shortcut") != 0;
const int width_bit = cout==320 ? 1 : cout==640 ? 2 : cout==1280 ? 4 : 0;
// The original path quantizes via a different generic packer on small grids.
// Require identical tiled packing semantics for both paths.
auto conv = [&](const QLayer& layer, const auto& norm, const bf16* input,
                int channels, const bf16* bias_in, const bf16* time_in,
                EpilogueMode ep, const bf16* res, bf16* target, int which) {
    const bool native = (implicit_tile_==320 || implicit_tile_==160 ||
        ((implicit_tile_==6 || (implicit_tile_==7 && layer.w7 && layer.sw7)) && hh%8==0 && ww%8==0 && cout%160==0) ||
        (implicit_tile_==128 && hh%16==0 && ww%16==0 && cout%32==0))
        && (implicit_widths_ & width_bit) && (implicit_convs_ & which)
        && hh%4==0 && ww%8==0 && rows%128==0 && channels%64==0
        && layer.stride==1 && layer.n==cout && layer.k==((9*channels+255)&~255);
    if (!bake_mode)
        hyper_gn_stats_coalesced(input,bias_in,time_in,d_stats_,batch,hw,channels,1e-5f,stream_);
    if (native) {
        // An in-place patch convolution can race other CTAs. The attention
        // output buffer is dead throughout the residual block.
        bf16* dst = input==target ? d_attn_o_ : target;
        if (!bake_mode) {
            launch_implicit3x3({input,bias_in,time_in,norm.w,norm.b,d_stats_,
                layer.gain,layer.sign,layer.w7?layer.w7:layer.w,layer.sw7?layer.sw7:layer.sw,
                ep==EpilogueMode::Plain ? nullptr : layer.bias,res,dst,
                hh,ww,channels,cout,layer.k,implicit_producers_,implicit_wide64_},batch,implicit_tile_,stream_);
        }
        return dst;
    }
    if (!bake_mode)
        hyper_pack_conv3x3_gn_silu(input,bias_in,time_in,norm.w,norm.b,d_stats_,
            layer.gain,layer.sign,batch,hh,ww,channels,layer.k,d_pk_[0],d_sf_[0],stream_);
    emit_gemm(layer,d_pk_[0],d_sf_[0],ep,res,target,rows);
    return target;
};
bf16* hidden=conv(c1,n1,x,cin,nullptr,nullptr,EpilogueMode::Plain,nullptr,d_gemm_y0_,1);
bf16* result=conv(c2,n2,hidden,cout,c1.bias,temb_ptr,
    shortcut ? EpilogueMode::Bias : EpilogueMode::BiasRes,
    shortcut ? nullptr : x,shortcut ? d_gemm_y0_ : out,2);
if (shortcut)
    run_linear(p + ".conv_shortcut",x,out,rows,cin,EpilogueMode::BiasRes,result);
else if (!bake_mode && result!=out)
    cuda_check(cudaMemcpyAsync(out,result,size_t(rows)*cout*sizeof(bf16),
        cudaMemcpyDeviceToDevice,stream_),"implicit output copy");
};
auto run_transformer = [&](int a_idx, const bf16* x, bf16* out, int hh, int ww, int c) {
const std::string &p = transformers_[a_idx], t = p + ".transformer_blocks.0.";
const int hw_orig = hh * ww, head_dim = c / 8;
const bool do_tome = (tome_mode > 0 && c == 320 && hh == 64 && ww == 64);
const int hw = do_tome ? (tome_mode == 1 ? 3072 : 2048) : hw_orig;
int rows = batch * hw;
const auto &gn_w = norms_.at(p + ".norm"), &ln1 = norms_.at(t + "norm1"), &ln2 = norms_.at(t + "norm2"), &ln3 = norms_.at(t + "norm3");
const auto &pin = layers_.at(p + ".proj_in"), &lq1 = layers_.at(t + "attn1.to_q"), &lk1 = layers_.at(t + "attn1.to_k"), &lv1 = layers_.at(t + "attn1.to_v");
const auto &lo1 = layers_.at(t + "attn1.to_out.0"), &lq2 = layers_.at(t + "attn2.to_q"), &lo2 = layers_.at(t + "attn2.to_out.0");
const auto &ff0 = layers_.at(t + "ff.net.0.proj"), &ff2 = layers_.at(t + "ff.net.2"), &pout = layers_.at(p + ".proj_out");
const bf16* x_in = x;
if (do_tome) {
if (!bake_mode) {
const int nw = (hh >> 1) * (ww >> 1);
if (tome_mode == 1) detail::tome_adaptive<1><<<dim3(nw/2, batch), 64, 0, stream_>>>(x, d_tome_buf_, d_tome_choice_);
else detail::tome_adaptive<2><<<dim3(nw/2, batch), 64, 0, stream_>>>(x, d_tome_buf_, d_tome_choice_);
}
x_in = d_tome_buf_;
}
if (!bake_mode) hyper_gn_pack_1x1(x_in, gn_w.w, gn_w.b, pin.gain, pin.sign, d_pk_[0], d_sf_[0], d_stats_, batch, hw, c, pin.k, 1e-6f, stream_);
emit_gemm(pin, d_pk_[0], d_sf_[0], EpilogueMode::Plain, nullptr, d_gemm_y0_, rows);
if (!bake_mode)
hyper_fused_ln_pack_qkv(d_gemm_y0_, pin.bias, ln1.w, ln1.b, d_trans_y_,
lq1.gain, lq1.sign, d_pk_[0], d_sf_[0],
lk1.gain, lk1.sign, d_pk_[1], d_sf_[1],
lv1.gain, lv1.sign, d_pk_[2], d_sf_[2], rows, c, lq1.k, stream_);
emit_gemm(lq1, d_pk_[0], d_sf_[0], EpilogueMode::Plain, nullptr, d_attn_q_, rows);
emit_gemm(lk1, d_pk_[1], d_sf_[1], EpilogueMode::Plain, nullptr, d_attn_k_, rows);
emit_gemm(lv1, d_pk_[2], d_sf_[2], EpilogueMode::Plain, nullptr, d_attn_v_, rows);
if (!bake_mode) hyper_self_attn_nvfp4(d_attn_q_, d_attn_k_, d_attn_v_, d_attn_o_, batch, hw, head_dim, stream_);
run_linear(t + "attn1.to_out.0", d_attn_o_, d_gemm_y0_, rows, c, EpilogueMode::Plain);
if (!bake_mode) hyper_fused_res_ln_pack(d_trans_y_, d_gemm_y0_, lo1.bias, ln2.w, ln2.b, lq2.gain, lq2.sign, d_pk_[0], d_sf_[0], rows, c, lq2.k, stream_);
emit_gemm(lq2, d_pk_[0], d_sf_[0], EpilogueMode::Plain, nullptr, d_attn_q_, rows);
if (shared_prefix && a_idx == 0) {
    // Expand the live set only. No hidden states cross diffusion steps.
    if (!bake_mode) {
        auto expand=[&](bf16* ptr) {
            const size_t plane=size_t(hw)*c;
            cuda_check(cudaMemcpyAsync(ptr+plane,ptr,plane*sizeof(bf16),
                cudaMemcpyDeviceToDevice,stream_), "expand shared CFG prefix");
        };
        expand(d_skip_[0]);
        expand(d_buf_a_);
        expand(d_trans_y_);
        expand(d_attn_q_);
    }
    batch=2;
    rows=batch*hw;
}
if (!bake_mode) hyper_cross_attn_77_nvfp4(a_idx, d_attn_q_, d_attn_o_, batch, kv_batch, hw, head_dim, stream_);
run_linear(t + "attn2.to_out.0", d_attn_o_, d_gemm_y0_, rows, c, EpilogueMode::Plain);
if (!bake_mode) hyper_fused_res_ln_pack(d_trans_y_, d_gemm_y0_, lo2.bias, ln3.w, ln3.b, ff0.gain, ff0.sign, d_pk_[0], d_sf_[0], rows, c, ff0.k, stream_);
emit_gemm(ff0, d_pk_[0], d_sf_[0], EpilogueMode::Bias, nullptr, d_gemm_y0_, rows);
if (!bake_mode) hyper_fused_geglu_interleaved_pack(d_gemm_y0_, ff2.gain, ff2.sign, d_pk_[0], d_sf_[0], rows, ff2.k, stream_);
emit_gemm(ff2, d_pk_[0], d_sf_[0], EpilogueMode::Plain, nullptr, d_gemm_y0_, rows);
if (!bake_mode) hyper_fused_res_pack(d_trans_y_, d_gemm_y0_, ff2.bias, pout.gain, pout.sign, d_pk_[0], d_sf_[0], rows, c, pout.k, stream_);
if (do_tome) {
emit_gemm(pout, d_pk_[0], d_sf_[0], EpilogueMode::Bias, nullptr, d_tome_buf_, rows);
if (!bake_mode) {
const int nw_u4 = ((hh >> 1) * (ww >> 1)) * 40;
if (tome_mode == 1) detail::tome_restore<1><<<dim3(nw_u4*4/256, batch), 256, 0, stream_>>>(d_tome_buf_, x, d_tome_choice_, out);
else detail::tome_restore<2><<<dim3(nw_u4*4/256, batch), 256, 0, stream_>>>(d_tome_buf_, x, d_tome_choice_, out);
}
} else {
emit_gemm(pout, d_pk_[0], d_sf_[0], EpilogueMode::BiasRes, x, out, rows);
}
};
auto run_conv_out = [&](const bf16* cur_in) {
const auto &nout = norms_.at("conv_norm_out"); const auto &cout = layers_.at("conv_out");
const int rows = batch * h8 * w8;
if (last) {
if (!bake_mode) {
hyper_gn_stats_coalesced(cur_in, nullptr, nullptr, d_stats_, batch, h8 * w8, 320, 1e-5f, stream_);
const int tot_u4 = rows * (320 >> 3);
detail::gn_apply_silu_1d_u4_kernel<<<(tot_u4 + 255) / 256, 256, 0, stream_>>>(
reinterpret_cast<const uint4*>(cur_in), reinterpret_cast<const uint4*>(nout.w),
reinterpret_cast<const uint4*>(nout.b), d_stats_, reinterpret_cast<uint4*>(d_h3_),
tot_u4, h8 * w8, 320 >> 3, 320 >> 5);
}
run_conv3x3("conv_out", d_h3_, d_gemm_y0_, h8, w8, 320, EpilogueMode::Plain);
} else {
if (!bake_mode) {
hyper_gn_stats_coalesced(cur_in, nullptr, nullptr, d_stats_, batch, h8 * w8, 320, 1e-5f, stream_);
hyper_pack_conv3x3_gn_silu(cur_in, nullptr, nullptr, nout.w, nout.b, d_stats_, cout.gain, cout.sign, batch, h8, w8, 320, cout.k, d_pk_[0], d_sf_[0], stream_);
}
emit_gemm(cout, d_pk_[0], d_sf_[0], EpilogueMode::Plain, nullptr, d_gemm_y0_, rows);
}
if (!bake_mode) detail::trim_add_bias_8to4_kernel<<<(rows * 4 + 255) / 256, 256, 0, stream_>>>(d_gemm_y0_, cout.bias, d_eps_out, rows);
};
if (dc_use_cache) {
const int rows0 = batch * h8 * w8;
run_conv3x3("conv_in", d_z_in, d_skip_[0], h8, w8, 4, EpilogueMode::Bias);
bf16* cur = d_dc_trunk_;
if (dc_branch >= 1) {
run_res(0, d_skip_[0], d_buf_a_, h8, w8, 320, 320);
run_transformer(0, d_buf_a_, d_skip_[1], h8, w8, 320);
run_concat(d_dc_trunk_, d_skip_[1], d_cat_, rows0, 320, 320);
run_res(20, d_cat_, d_buf_a_, h8, w8, 640, 320);
run_transformer(14, d_buf_a_, d_buf_b_, h8, w8, 320);
cur = d_buf_b_;
}
run_concat(cur, d_skip_[0], d_cat_, rows0, 320, 320);
run_res(21, d_cat_, d_buf_a_, h8, w8, 640, 320);
run_transformer(15, d_buf_a_, d_buf_b_, h8, w8, 320);
run_conv_out(d_buf_b_);
return;
}
const int chs[4] = {320, 640, 1280, 1280}, up_chs[4] = {1280, 1280, 640, 320};
int cur_h = h8, cur_w = w8, cur_c = 320, res_idx = 0, attn_idx = 0, skip_top = 0, skip_ch[12]{};
run_conv3x3("conv_in", d_z_in, d_skip_[0], cur_h, cur_w, 4, EpilogueMode::Bias);
skip_ch[skip_top++] = 320;
bf16* cur = d_skip_[0];
for (int st = 0; st < 4; ++st) {
const int out_c = chs[st];
for (int i = 0; i < 2; ++i) {
if (st < 3) {
run_res(res_idx++, cur, d_buf_a_, cur_h, cur_w, cur_c, out_c); cur_c = out_c;
run_transformer(attn_idx++, d_buf_a_, d_skip_[skip_top], cur_h, cur_w, cur_c);
} else {
run_res(res_idx++, cur, d_skip_[skip_top], cur_h, cur_w, cur_c, out_c); cur_c = out_c;
}
cur = d_skip_[skip_top]; skip_ch[skip_top++] = cur_c;
}
if (st < 3) {
run_conv3x3("down_blocks." + std::to_string(st) + ".downsamplers.0.conv", cur, d_skip_[skip_top], cur_h, cur_w, cur_c, EpilogueMode::Bias);
cur_h /= 2; cur_w /= 2; cur = d_skip_[skip_top]; skip_ch[skip_top++] = cur_c;
}
}
run_res(res_idx++, cur, d_buf_a_, cur_h, cur_w, 1280, 1280);
run_transformer(attn_idx++, d_buf_a_, d_buf_b_, cur_h, cur_w, 1280);
run_res(res_idx++, d_buf_b_, d_buf_a_, cur_h, cur_w, 1280, 1280);
cur = d_buf_a_;
for (int st = 0; st < 4; ++st) {
const int out_c = up_chs[st];
for (int i = 0; i < 3; ++i) {
--skip_top;
const int sc = skip_ch[skip_top];
run_concat(cur, d_skip_[skip_top], d_cat_, batch * cur_h * cur_w, cur_c, sc);
run_res(res_idx++, d_cat_, d_buf_a_, cur_h, cur_w, cur_c + sc, out_c); cur_c = out_c;
if (st == 0) { cur = d_buf_a_; }
else {
const bool capture_dc = dc_write_cache && (st == 3) && ((dc_branch == 0 && i == 1) || (dc_branch >= 1 && i == 0));
bf16* t_out = capture_dc ? d_dc_trunk_ : d_buf_b_;
run_transformer(attn_idx++, d_buf_a_, t_out, cur_h, cur_w, cur_c);
cur = t_out;
}
}
if (st < 3) {
if (!bake_mode) {
const int oh = cur_h * 2, ow = cur_w * 2, c8 = cur_c >> 3, tot_u4 = batch * oh * ow * c8;
detail::upsample2x_1d_u4_kernel<<<(tot_u4 + 255) / 256, 256, 0, stream_>>>(
reinterpret_cast<const uint4*>(cur), reinterpret_cast<uint4*>(d_up_), tot_u4, cur_h, cur_w, c8);
}
cur_h *= 2; cur_w *= 2;
bf16* up_dst = (last && st == 2) ? d_h2_ : d_buf_b_;
run_conv3x3("up_blocks." + std::to_string(st) + ".upsamplers.0.conv", d_up_, up_dst, cur_h, cur_w, cur_c, EpilogueMode::Bias);
cur = up_dst;
}
}
run_conv_out(cur);
}
void bake_and_capture(
int h, int w, int steps, bool guided, int cfg_steps,
ScheduleMode mode, int dc_branch, int dc_interval, bool capture_graph) {
const int h8 = h / 8, w8 = w / 8, elems = h8 * w8 * 4;
const int kv_b = guided ? 2 : 1;
const int eff_cfg_steps = guided ? ((cfg_steps > 0) ? std::min(cfg_steps, steps - 1) : (steps - 1)) : 0;
const bool dc_enabled = (mode == ScheduleMode::DeepCache4Step) && (steps >= 3);
const int cur_tome = detail::env_int("HYPER_TOME", 0);
const int cur_tome_late_raw = detail::env_int("HYPER_TOME_LATE", -1);
const int cur_tome_late = (cur_tome_late_raw >= 0) ? cur_tome_late_raw : cur_tome;
const int cur_tome_late_steps = std::max(0, std::min(steps, detail::env_int("HYPER_TOME_LATE_STEPS", 2)));
const int late_start = steps - cur_tome_late_steps;
const int cur_cc = detail::env_int("HYPER_CFG_CACHE", 1);

bool need_b2_early = false, need_b1_early = false, need_b2_late = false, need_b1_late = false;
for (int i = 0; i < steps - 1; ++i) {
const bool sg = (i < eff_cfg_steps);
const bool is_late = (i >= late_start) && (cur_tome_late != cur_tome);
if (sg) { if (is_late) need_b2_late = true; else need_b2_early = true; }
else    { if (is_late) need_b1_late = true; else need_b1_early = true; }
}
const int last_tome = ((steps - 1) >= late_start) ? cur_tome_late : cur_tome;

const bool shape_changed =
(graph_h_ != h || graph_w_ != w || graph_steps_ != steps || graph_guided_ != guided ||
graph_cfg_steps_ != eff_cfg_steps || graph_mode_ != mode || graph_tome_ != cur_tome ||
graph_tome_late_ != cur_tome_late_raw || graph_tome_late_steps_ != cur_tome_late_steps ||
graph_cfg_cache_ != cur_cc || graph_dc_branch_ != dc_branch || graph_dc_int_ != dc_interval);
std::vector<uint8_t> h_params;
size_t slot_idx = 0;
if (shape_changed || baked_last_b1_.empty()) {
destroy_graph();
const size_t slot_bytes = hyper_gemm_params_slot_bytes();
h_params.assign(kMaxBakedSlots * slot_bytes, 0);
baked_full_b2_.clear(); baked_full_b1_.clear(); baked_full_b2_late_.clear(); baked_full_b1_late_.clear();
baked_dc_main_.clear(); baked_last_b1_.clear();
if (need_b2_early) {
run_unet_pass(2, h8, w8, false, dc_enabled, false, dc_branch, cur_tome,
d_z2_, d_times_, kv_b, d_eps4_, baked_full_b2_, true, h_params, slot_idx);
}
if (need_b1_early) {
run_unet_pass(1, h8, w8, false, dc_enabled && !need_b2_early, false, dc_branch, cur_tome,
d_z_, d_times_, kv_b, d_eps4_, baked_full_b1_, true, h_params, slot_idx);
}
if (need_b2_late) {
run_unet_pass(2, h8, w8, false, dc_enabled, false, dc_branch, cur_tome_late,
d_z2_, d_times_, kv_b, d_eps4_, baked_full_b2_late_, true, h_params, slot_idx);
}
if (need_b1_late) {
run_unet_pass(1, h8, w8, false, false, false, dc_branch, cur_tome_late,
d_z_, d_times_, kv_b, d_eps4_, baked_full_b1_late_, true, h_params, slot_idx);
}
if (dc_enabled) {
const int dc_b = (eff_cfg_steps > 0) ? 2 : 1;
run_unet_pass(dc_b, h8, w8, false, false, true, dc_branch, cur_tome,
dc_b == 2 ? d_z2_ : d_z_, d_times_, kv_b, d_eps4_, baked_dc_main_, true, h_params, slot_idx);
}
run_unet_pass(1, h8, w8, true, false, false, dc_branch, last_tome,
d_z_, d_times_, kv_b, d_eps4_, baked_last_b1_, true, h_params, slot_idx);
cudaMemcpyAsync(d_params_pool_, h_params.data(), slot_idx * slot_bytes, cudaMemcpyHostToDevice, stream_);
hyper_gemm_release_tma_fence(stream_);
cuda_check(cudaStreamSynchronize(stream_), "HyperEngine bake sync");
graph_h_ = h; graph_w_ = w; graph_steps_ = steps; graph_guided_ = guided;
graph_cfg_steps_ = eff_cfg_steps; graph_mode_ = mode;
graph_dc_branch_ = dc_branch; graph_dc_int_ = dc_interval;
graph_tome_ = cur_tome; graph_tome_late_ = cur_tome_late_raw; graph_tome_late_steps_ = cur_tome_late_steps;
graph_cfg_cache_ = cur_cc;
}
const auto& ts = cached_timesteps_;
constexpr size_t kTimeStrideCols = 21760;
auto record_full_pipeline = [&]() {
const int n4 = (elems + 3) / 4;
detail::philox_randn_bf16_dyn_kernel<<<(n4 + 255) / 256, 256, 0, stream_>>>(d_z_, elems, d_ctrl_, 0ULL);
for (int i = 0; i < steps - 1; ++i) {
const bf16* t_row = d_times_ + size_t(i) * kTimeStrideCols;
const bool step_guided = (i < eff_cfg_steps);
const bool is_cached = dc_enabled && (i > 0) && ((i % std::max(1, dc_interval)) != 0);
if (step_guided) detail::dup_b2_bf16_kernel<<<(elems + 255) / 256, 256, 0, stream_>>>(d_z_, d_z2_, elems);
const bool is_late = (i >= late_start) && (cur_tome_late != cur_tome);
const int step_tome = is_late ? cur_tome_late : cur_tome;
if (is_cached) {
run_unet_pass(step_guided ? 2 : 1, h8, w8, false, false, true, dc_branch, cur_tome,
step_guided ? d_z2_ : d_z_, t_row, kv_b, d_eps4_, baked_dc_main_, false, h_params, slot_idx);
} else if (step_guided) {
run_unet_pass(2, h8, w8, false, dc_enabled, false, dc_branch, step_tome,
d_z2_, t_row, kv_b, d_eps4_, is_late ? baked_full_b2_late_ : baked_full_b2_, false, h_params, slot_idx);
} else {
run_unet_pass(1, h8, w8, false, dc_enabled && !need_b2_early, false, dc_branch, step_tome,
d_z_, t_row, kv_b, d_eps4_, is_late ? baked_full_b1_late_ : baked_full_b1_, false, h_params, slot_idx);
}
const int t_cur = ts[i], t_prev = ts[i + 1];
const float a_t = alphas_cumprod_[t_cur], a_prev = alphas_cumprod_[t_prev];
const float sc_t = float(t_cur) * 10.0f, sd2 = 0.25f;
const bool use_cfg_cache = (detail::env_int("HYPER_CFG_CACHE", 1) != 0) && guided;
const float delta_decay = (!step_guided && use_cfg_cache && eff_cfg_steps > 0)
? std::pow(0.85f, float(i - eff_cfg_steps + 1)) : 0.0f;
detail::lcm_step_dyn_kernel<<<(n4 + 255) / 256, 256, 0, stream_>>>(
d_eps4_, d_z_, d_z_next_, use_cfg_cache ? d_cfg_delta_ : nullptr, delta_decay,
elems, step_guided, d_ctrl_,
1.0f / std::sqrt(a_t), std::sqrt(1.0f - a_t),
sc_t / std::sqrt(sc_t * sc_t + sd2), sd2 / (sc_t * sc_t + sd2),
std::sqrt(a_prev), std::sqrt(1.0f - a_prev), uint64_t(i + 1) * 1048576ULL);
cudaMemcpyAsync(d_z_, d_z_next_, size_t(elems) * 2, cudaMemcpyDeviceToDevice, stream_);
}
const bf16* t_last_row = d_times_ + size_t(steps - 1) * kTimeStrideCols;
run_unet_pass(1, h8, w8, true, false, false, dc_branch, last_tome,
d_z_, t_last_row, kv_b, d_eps4_, baked_last_b1_, false, h_params, slot_idx);
const float ab = alphas_cumprod_[ts[steps - 1]];
detail::compute_z0_f32_kernel<<<(elems + 255) / 256, 256, 0, stream_>>>(
d_z_, d_eps4_, d_z0_f32_, elems, 1.0f / std::max(std::sqrt(ab), 1e-4f), std::sqrt(std::max(1.0f - ab, 1e-8f)));
dwd_.forward(d_h2_, d_h3_, d_z0_f32_, t_last_row, d_rgb_, h, w, stream_);
};
if (!capture_graph) { record_full_pipeline(); return; }
DeviceStepControl warm{1, 1.2f, 0};
cudaMemcpyAsync(d_ctrl_, &warm, sizeof(warm), cudaMemcpyHostToDevice, stream_);
record_full_pipeline();
cuda_check(cudaStreamSynchronize(stream_), "HyperEngine pre-capture warmup");
cuda_check(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeGlobal), "BeginCapture");
record_full_pipeline();
cuda_check(cudaStreamEndCapture(stream_, &graph_), "EndCapture");
cuda_check(cudaGraphInstantiate(&graph_exec_, graph_, 0ULL), "GraphInstantiate");
}
public:
~HyperEngine() {
destroy_graph();
hyper_attn_release();
if (h_rgb_) cudaFreeHost(h_rgb_);
for (void* p : weight_allocs_) cudaFree(p);
if (d_params_pool_) cudaFree(d_params_pool_);
if (lt_) cublasLtDestroy(lt_);
if (stream_) cudaStreamDestroy(stream_);
}
void load(const std::string& root_dir) {
root_ = root_dir;
int dev = 0; cudaDeviceProp prop{};
cuda_check(cudaGetDevice(&dev), "cudaGetDevice");
cuda_check(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
if (prop.major != 12 || prop.minor != 0)
throw std::runtime_error("[HyperSM120] Native SM120a (compute 12.0) GPU required");
cuda_check(cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking), "cudaStreamCreateWithFlags");
if (cublasLtCreate(&lt_) != CUBLAS_STATUS_SUCCESS) throw std::runtime_error("[HyperSM120] cublasLtCreate failed");
hyper_gemm_init_device();
init_lcm_schedule();
tokenizer_.load(root_ + "/tokenizer");
clip_.load(root_ + "/textencoder/model.safetensors", lt_, stream_);
load_unet(root_ + "/unet");
dwd_.load(root_ + "/DWDhead/sd15_dwd_l4_ema.safetensors", lt_, stream_);
auto blank_ids = tokenizer_.encode("");
clip_.encode_to_bf16(blank_ids.data(), 1, d_blank_emb_, stream_);
cuda_check(cudaStreamSynchronize(stream_), "HyperEngine load sync");
}
const uint8_t* generate(const HyperRunConfig& cfg, HyperTimings* out_timings = nullptr) {
if (cfg.height <= 0 || cfg.width <= 0 || cfg.height % 64 || cfg.width % 64)
throw std::runtime_error("[HyperSM120] Height and width must be positive multiples of 64");
int eff_steps = cfg.steps;
float eff_cfg = cfg.guidance;
if (cfg.schedule_mode == ScheduleMode::OneStepTurbo) { eff_steps = 1; eff_cfg = 1.0f; }
else if (cfg.schedule_mode == ScheduleMode::Fast2StepCfg1){ eff_steps = std::min(eff_steps, 2); eff_cfg = 1.0f; }
if (eff_steps < 1 || eff_steps > 50) throw std::runtime_error("[HyperSM120] Steps must be in 1..50");
ensure_arena(cfg.height, cfg.width);
const bool guided = (eff_cfg > 1.0f && eff_steps > 1);
const int batch_ctx = guided ? 2 : 1;
const int cfg_steps = detail::env_int("HYPER_CFG_STEPS", 0);
const auto t0 = std::chrono::high_resolution_clock::now();
cudaEvent_t ev0, ev1, ev2;
cudaEventCreate(&ev0); cudaEventCreate(&ev1); cudaEventCreate(&ev2);
cudaEventRecord(ev0, stream_);
auto ts = make_lcm_timesteps(eff_steps);
prepare_times(ts);
const bool need_cond = (cfg.prompt != cached_prompt_ || cfg.negative != cached_neg_ || guided != cached_guided_);
if (need_cond) {
auto cond_ids = tokenizer_.encode(cfg.prompt);
if (guided) {
if (cfg.negative.empty()) {
cudaMemcpyAsync(d_ctx_bf16_, d_blank_emb_, 77 * 768 * 2, cudaMemcpyDeviceToDevice, stream_);
clip_.encode_to_bf16(cond_ids.data(), 1, d_ctx_bf16_ + 77 * 768, stream_);
} else {
auto neg_ids = tokenizer_.encode(cfg.negative);
std::vector<int32_t> both(154);
std::memcpy(both.data(), neg_ids.data(), 77 * sizeof(int32_t));
std::memcpy(both.data() + 77, cond_ids.data(), 77 * sizeof(int32_t));
clip_.encode_to_bf16(both.data(), 2, d_ctx_bf16_, stream_);
}
} else {
clip_.encode_to_bf16(cond_ids.data(), 1, d_ctx_bf16_, stream_);
}
prepare_kv(batch_ctx);
cached_prompt_ = cfg.prompt; cached_neg_ = cfg.negative; cached_guided_ = guided;
}
const int eff_cfg_steps = guided ? ((cfg_steps > 0) ? std::min(cfg_steps, eff_steps - 1) : (eff_steps - 1)) : 0;
const bool need_graph_rebuild =
!graph_exec_ || graph_h_ != cfg.height || graph_w_ != cfg.width ||
graph_steps_ != eff_steps || graph_guided_ != guided ||
graph_cfg_steps_ != eff_cfg_steps || graph_mode_ != cfg.schedule_mode ||
graph_tome_ != detail::env_int("HYPER_TOME", 0) || graph_tome_late_ != detail::env_int("HYPER_TOME_LATE", -1) ||
graph_tome_late_steps_ != std::max(0, std::min(eff_steps, detail::env_int("HYPER_TOME_LATE_STEPS", 2))) ||
graph_cfg_cache_ != detail::env_int("HYPER_CFG_CACHE", 1) ||
graph_dc_branch_ != cfg.cache_branch || graph_dc_int_ != cfg.cache_interval;
if (cfg.use_cuda_graph && need_graph_rebuild) {
bake_and_capture(cfg.height, cfg.width, eff_steps, guided, cfg_steps,
cfg.schedule_mode, cfg.cache_branch, cfg.cache_interval, true);
}
DeviceStepControl ctrl{cfg.seed, eff_cfg, 0};
cudaMemcpyAsync(d_ctrl_, &ctrl, sizeof(ctrl), cudaMemcpyHostToDevice, stream_);
cudaEventRecord(ev1, stream_);
if (cfg.use_cuda_graph) {
cuda_check(cudaGraphLaunch(graph_exec_, stream_), "cudaGraphLaunch");
} else {
bake_and_capture(cfg.height, cfg.width, eff_steps, guided, cfg_steps,
cfg.schedule_mode, cfg.cache_branch, cfg.cache_interval, false);
}
cudaMemcpyAsync(h_rgb_, d_rgb_, size_t(cfg.height) * cfg.width * 3, cudaMemcpyDeviceToHost, stream_);
cudaEventRecord(ev2, stream_);
cuda_check(cudaStreamSynchronize(stream_), "HyperEngine generate sync");
const auto t1 = std::chrono::high_resolution_clock::now();
if (out_timings) {
cudaEventElapsedTime(&out_timings->clip_kv_ms, ev0, ev1);
cudaEventElapsedTime(&out_timings->graph_gpu_ms, ev1, ev2);
out_timings->wall_rgb_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
}
cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
return h_rgb_;
}
};
HyperEngine* hyper_engine_create() { return new HyperEngine(); }
void hyper_engine_destroy(HyperEngine* eng) { delete eng; }
void hyper_engine_load(HyperEngine* eng, const std::string& root_dir) { eng->load(root_dir); }
const uint8_t* hyper_engine_generate(HyperEngine* eng, const HyperRunConfig& cfg, HyperTimings* out_timings) {
return eng->generate(cfg, out_timings);
}
} // namespace hyper
