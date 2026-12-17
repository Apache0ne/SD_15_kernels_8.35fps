// ============================================================================
// HyperSM120 — Clean-Slate V10.1 Novel Runtime for RTX 5060 (SM120a / GB206)
// Split File: hyper_gemm_evt.cu (CUTLASS 4.2.1 SM120a MXFP4 GEMM + EVT Engine ONLY)
// NOTE: Packing & GroupNorm Stats kernels moved to hyper_pack.cu for ~2s packer rebuilds.
//
// Novel Optimizations for 8-Step Full-Quality SD1.5 Inference:
//   1. Extended 5-Schedule SM120a CUTLASS MXFP4 Matrix x 3 EVT Epilogues:
//        0: 128x128x128 Cooperative
//        1: 128x128x128 Pingpong
//        2: 256x128x128 Cooperative
//        3: 128x128x256 Cooperative (Extended-K: 2x fewer TMA/barrier steps on 3x3 convs)
//        4: 128x256x128 Cooperative (Extended-N: 2x fewer activation reads on N>=1280)
//      + Throttle-immune rotated interleaved autotuner & v9 GPU-keyed disk cache
//        (hyper_sm120_gemm_v9_cache.txt; override via HYPER_RETUNE=1 / HYPER_NO_CACHE=1).
//   2. 58.4% Same-Lane Horizontal Register-Shift 3x3 Conv Pack (warp8g):
//        - Exploits the exact c*9 + ky*3 + kx tap layout so 58.4% of SMEM LDS.U16
//          loads across dx=0..TW-1 become zero-cost register shifts (100% bit-exact).
//        - Precomputed per-channel affine GN float2{scale, shift} (1 LDS.128 + 2 FFMA).
//   3. Option B Interleaved-GEGLU Fused Path (hyper_fused_geglu_interleaved_pack):
//        - Pairs with EVT EpilogueMode::Bias on interleaved ff.net.0.proj weights
//          so [val_0..7, gate_0..7] sit in adjacent 16B uint4s (same 32B L2 sector,
//          zero bias LDG, zero d_ff stride). Legacy hyper_fused_geglu_pack retained.
//   4. Single-Kernel Vectorized Deterministic GroupNorm Stats (16B/8B/4B loads,
//      zero atomicAdd, zero partials buffer, zero finalize kernel launch).
//   5. 100% GPU-resident execution (zero CPU/RAM offload).
// ============================================================================

#include "hyper_sm120_core.h"

#include <algorithm>
#include <array>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "cutlass/cutlass.h"
#include "cute/tensor.hpp"
#include "cutlass/gemm/dispatch_policy.hpp"
#include "cutlass/gemm/collective/collective_builder.hpp"
#include "cutlass/epilogue/collective/collective_builder.hpp"
#include "cutlass/epilogue/fusion/operations.hpp"
#include "cutlass/gemm/device/gemm_universal_adapter.h"
#include "cutlass/gemm/kernel/gemm_universal.hpp"
#include "cutlass/detail/sm100_blockscaled_layout.hpp"
#include "cutlass/util/packed_stride.hpp"

namespace hyper {

// ----------------------------------------------------------------------------
// 0. Public API Declarations (linked by hyper_unet_graph.cu)
// ----------------------------------------------------------------------------
enum class EpilogueMode : uint8_t {
    Plain   = 0, // D = acc
    Bias    = 1, // D = acc + bias
    BiasRes = 2  // D = acc + residual + bias
};

struct BakedHyperGemm {
    const void*  d_params   = nullptr;
    dim3         grid{0, 0, 0};
    dim3         block{0, 0, 0};
    int          smem_bytes = 0;
    uint8_t      variant    = 0; // 0=Coop128, 1=Ping128, 2=Coop256M, 3=Coop128K256, 4=Coop128N256
    EpilogueMode epilogue   = EpilogueMode::Plain;
};

size_t hyper_gemm_params_slot_bytes();
size_t hyper_gemm_max_workspace_bytes(int m, int n, int k);
void   hyper_gemm_init_device();

void hyper_gemm_immediate(
    const uint8_t* a, const uint8_t* sa,
    const uint8_t* w, const uint8_t* sw,
    const bf16* bias, const bf16* residual, bf16* y,
    EpilogueMode epilogue, int m, int n, int k,
    void* work, size_t work_bytes, cudaStream_t stream);

void hyper_gemm_bake(
    const uint8_t* a, const uint8_t* sa,
    const uint8_t* w, const uint8_t* sw,
    const bf16* bias, const bf16* residual, bf16* y,
    EpilogueMode epilogue, int m, int n, int k,
    void* d_ws, size_t ws_bytes,
    void* h_param_dst, void* d_param_addr,
    BakedHyperGemm* out, cudaStream_t stream);

void hyper_gemm_release_tma_fence(cudaStream_t stream);
void hyper_gemm_launch_baked(const BakedHyperGemm& g, cudaStream_t stream);

// ============================================================================
// PART 1: EXTENDED 5-SCHEDULE SM120a CUTLASS MXFP4 GEMM + EVT ENGINE
// ============================================================================
namespace gemm_evt {
using namespace cute;
using L       = cutlass::layout::RowMajor;
using R       = cutlass::layout::ColumnMajor;
using Arch    = cutlass::arch::Sm120;
using Class   = cutlass::arch::OpClassBlockScaledTensorOp;
using F4      = cutlass::mx_float4_t<cutlass::float_e2m1_t>;
using BF      = cutlass::bfloat16_t;
using Cluster = cute::Shape<_1, _1, _1>;

constexpr int  kNumVariants     = 5;
constexpr int  kWarmupRounds    = 4;
constexpr int  kTimedRounds     = 9;
constexpr int  kInnerRepeats    = 4;
constexpr char kCacheFilename[] = "hyper_sm120_gemm_v9_cache.txt";

using FusionPlain   = cutlass::epilogue::fusion::LinearCombination<BF, float, void, float>;
using FusionBias    = cutlass::epilogue::fusion::LinCombPerColBias<BF, float, BF, void, float>;
using FusionBiasRes = cutlass::epilogue::fusion::LinCombPerColBias<BF, float, BF, BF, float>;

template <typename BlockShape, typename KernelSched, typename ElementC, typename FusionOp>
struct GemmSpec {
    using Ep = typename cutlass::epilogue::collective::CollectiveBuilder<
        Arch, Class, BlockShape, Cluster,
        cutlass::epilogue::collective::EpilogueTileAuto,
        float, float, ElementC, L, 8, BF, L, 8,
        cutlass::epilogue::collective::EpilogueScheduleAuto,
        FusionOp>::CollectiveOp;
    using Main = typename cutlass::gemm::collective::CollectiveBuilder<
        Arch, Class, F4, L, 32, F4, R, 32, float, BlockShape, Cluster,
        cutlass::gemm::collective::StageCountAutoCarveout<int(sizeof(typename Ep::SharedStorage))>,
        KernelSched>::CollectiveOp;
    using Op     = cutlass::gemm::kernel::GemmUniversal<cute::Shape<int, int, int, int>, Main, Ep, void>;
    using Params = typename Op::Params;
    using Layout = typename Main::Sm1xxBlkScaledConfig;
    static_assert(sizeof(Params) % 16 == 0 && alignof(Params) >= 128 && sizeof(Params) < 32752);
};

using Shape128     = cute::Shape<_128, _128, _128>;
using Shape256M    = cute::Shape<_256, _128, _128>;
using Shape128K256 = cute::Shape<_128, _128, _256>;
using Shape128N256 = cute::Shape<_128, _256, _128>;
using SchedCoop    = cutlass::gemm::KernelTmaWarpSpecializedCooperative;
using SchedPing    = cutlass::gemm::KernelTmaWarpSpecializedPingpong;

// 15 compiled SM120a kernels: 5 schedules x 3 EVT epilogue modes
using Spec0_Plain = GemmSpec<Shape128,     SchedCoop, void, FusionPlain>;
using Spec1_Plain = GemmSpec<Shape128,     SchedPing, void, FusionPlain>;
using Spec2_Plain = GemmSpec<Shape256M,    SchedCoop, void, FusionPlain>;
using Spec3_Plain = GemmSpec<Shape128K256, SchedCoop, void, FusionPlain>;
using Spec4_Plain = GemmSpec<Shape128N256, SchedCoop, void, FusionPlain>;

using Spec0_Bias  = GemmSpec<Shape128,     SchedCoop, void, FusionBias>;
using Spec1_Bias  = GemmSpec<Shape128,     SchedPing, void, FusionBias>;
using Spec2_Bias  = GemmSpec<Shape256M,    SchedCoop, void, FusionBias>;
using Spec3_Bias  = GemmSpec<Shape128K256, SchedCoop, void, FusionBias>;
using Spec4_Bias  = GemmSpec<Shape128N256, SchedCoop, void, FusionBias>;

using Spec0_Res   = GemmSpec<Shape128,     SchedCoop, BF,   FusionBiasRes>;
using Spec1_Res   = GemmSpec<Shape128,     SchedPing, BF,   FusionBiasRes>;
using Spec2_Res   = GemmSpec<Shape256M,    SchedCoop, BF,   FusionBiasRes>;
using Spec3_Res   = GemmSpec<Shape128K256, SchedCoop, BF,   FusionBiasRes>;
using Spec4_Res   = GemmSpec<Shape128N256, SchedCoop, BF,   FusionBiasRes>;

template <typename ParamsT>
struct Payload { uint32_t u[sizeof(ParamsT) / 4]; };

template <typename ParamsT>
__global__ void publish_one(Payload<ParamsT> blob, uint4* ptr) {
    if (threadIdx.x == 0) {
        #pragma unroll
        for (int j = 0; j < int(sizeof(ParamsT) / 16); ++j) {
            const auto* v = blob.u + 4 * j;
            ptr[j] = make_uint4(v[0], v[1], v[2], v[3]);
        }
        cute::tma_descriptor_fence_release();
    }
}

__global__ void release_tma_fence_kernel() {
    if (threadIdx.x == 0) cute::tma_descriptor_fence_release();
}

template <typename EpilogueParams>
__device__ __forceinline__ void acquire_epilogue_tma(const EpilogueParams& ep) {
    cute::tma_descriptor_fence_acquire(ep.tma_store_d.get_tma_descriptor());
    if constexpr (requires { ep.tma_load_c.get_tma_descriptor(); }) {
        cute::tma_descriptor_fence_acquire(ep.tma_load_c.get_tma_descriptor());
    }
}

template <typename Spec>
__global__ __launch_bounds__(Spec::Op::MaxThreadsPerBlock, Spec::Op::MinBlocksPerMultiprocessor)
void hyper_mxfp4_kernel(const typename Spec::Params* __restrict__ p) {
    extern __shared__ char mem[];
    if (threadIdx.x == 0) {
        const auto& m = p->mainloop;
        cute::tma_descriptor_fence_acquire(m.tma_load_a.get_tma_descriptor());
        cute::tma_descriptor_fence_acquire(m.tma_load_b.get_tma_descriptor());
        cute::tma_descriptor_fence_acquire(m.tma_load_sfa.get_tma_descriptor());
        cute::tma_descriptor_fence_acquire(m.tma_load_sfb.get_tma_descriptor());
        acquire_epilogue_tma(p->epilogue);
    }
    __syncthreads();
    typename Spec::Op op;
    op(*p, mem);
}

template <typename Spec>
static void init_spec_smem() {
    cuda_check(
        cudaFuncSetAttribute(
            hyper_mxfp4_kernel<Spec>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            Spec::Op::SharedStorageSize),
        "cudaFuncSetAttribute hyper_mxfp4_kernel");
}

inline bool env_flag_enabled(const char* name) {
#ifdef _WIN32
    char* val = nullptr;
    size_t len = 0;
    if (_dupenv_s(&val, &len, name) != 0 || !val) return false;
    const bool on = (val[0] != '\0' && val[0] != '0');
    std::free(val);
    return on;
#else
    const char* val = std::getenv(name);
    return val && val[0] != '\0' && val[0] != '0';
#endif
}

inline uint64_t pack_shape_key(EpilogueMode ep, int m, int n, int k) {
    return (uint64_t(static_cast<uint8_t>(ep) & 0x3u) << 60)
         | (uint64_t(uint32_t(m) & 0xFFFFFu) << 40)
         | (uint64_t(uint32_t(n) & 0xFFFFFu) << 20)
         |  uint64_t(uint32_t(k) & 0xFFFFFu);
}

inline void unpack_shape_key(uint64_t key, int& ep, int& m, int& n, int& k) {
    ep = int((key >> 60) & 0x3u);
    m  = int((key >> 40) & 0xFFFFFu);
    n  = int((key >> 20) & 0xFFFFFu);
    k  = int( key        & 0xFFFFFu);
}

template <typename Spec, EpilogueMode Mode>
inline typename Spec::Op::Arguments make_args(
    const uint8_t* a, const uint8_t* sa,
    const uint8_t* w, const uint8_t* sw,
    const bf16* bias, const bf16* residual, bf16* y,
    int m, int n, int k) {
    using Op     = typename Spec::Op;
    using Layout = typename Spec::Layout;
    auto shape = cute::make_shape(m, n, k, 1);
    auto da = cutlass::make_cute_packed_stride(typename Op::StrideA{}, {m, k, 1});
    auto db = cutlass::make_cute_packed_stride(typename Op::StrideB{}, {n, k, 1});
    auto dd = cutlass::make_cute_packed_stride(typename Op::StrideD{}, {m, n, 1});

    using V = cutlass::float_e2m1_t;
    using S = cutlass::float_ue8m0_t;
    typename Op::MainloopArguments main_args{
        reinterpret_cast<const V*>(a), da,
        reinterpret_cast<const V*>(w), db,
        reinterpret_cast<const S*>(sa), Layout::tile_atom_to_shape_SFA(shape),
        reinterpret_cast<const S*>(sw), Layout::tile_atom_to_shape_SFB(shape)
    };

    typename Op::EpilogueArguments epi_args{};
    epi_args.ptr_D = reinterpret_cast<BF*>(y);
    epi_args.dD    = dd;
    epi_args.thread.alpha = 1.0f;
    epi_args.thread.beta  = (Mode == EpilogueMode::BiasRes && residual != nullptr) ? 1.0f : 0.0f;

    if constexpr (Mode == EpilogueMode::Bias || Mode == EpilogueMode::BiasRes) {
        epi_args.thread.bias_ptr = reinterpret_cast<const BF*>(bias);
    }
    if constexpr (Mode == EpilogueMode::BiasRes) {
        epi_args.ptr_C = reinterpret_cast<const BF*>(residual);
        epi_args.dC    = cutlass::make_cute_packed_stride(typename Op::StrideC{}, {m, n, 1});
    } else {
        epi_args.ptr_C = nullptr;
        epi_args.dC    = typename Op::StrideC{};
    }

    return typename Op::Arguments{
        cutlass::gemm::GemmUniversalMode::kGemm, shape, main_args, epi_args
    };
}

template <typename Spec, EpilogueMode Mode>
static size_t ws_size_for(int m, int n, int k) {
    auto a = make_args<Spec, Mode>(nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, m, n, k);
    return Spec::Op::get_workspace_size(a);
}

template <typename ParamsT>
inline bool tma_aligned(const ParamsT& params) {
    auto valid = [&](const void* t) { return ((uintptr_t(t) - uintptr_t(&params)) & 127) == 0; };
    bool ok = valid(params.mainloop.tma_load_a.get_tma_descriptor())
           && valid(params.mainloop.tma_load_b.get_tma_descriptor())
           && valid(params.mainloop.tma_load_sfa.get_tma_descriptor())
           && valid(params.mainloop.tma_load_sfb.get_tma_descriptor())
           && valid(params.epilogue.tma_store_d.get_tma_descriptor());
    if constexpr (requires { params.epilogue.tma_load_c.get_tma_descriptor(); }) {
        ok = ok && valid(params.epilogue.tma_load_c.get_tma_descriptor());
    }
    return ok;
}

template <typename Spec, EpilogueMode Mode>
bool try_build_params(
    const uint8_t* a, const uint8_t* sa,
    const uint8_t* w, const uint8_t* sw,
    const bf16* bias, const bf16* residual, bf16* y,
    int m, int n, int k, void* d_ws, size_t ws_bytes,
    void* h_param_dst, const void* d_param_addr, uint8_t variant_id,
    BakedHyperGemm* out, cudaStream_t stream) {
    using Op = typename Spec::Op;
    auto args = make_args<Spec, Mode>(a, sa, w, sw, bias, residual, y, m, n, k);
    if (!Op::can_implement(args)) return false;
    const size_t need = Op::get_workspace_size(args);
    if (need > ws_bytes) return false;
    if (need > 0 && Op::initialize_workspace(args, d_ws, stream) != cutlass::Status::kSuccess)
        return false;
    auto params = Op::to_underlying_arguments(args, d_ws);
    if (!tma_aligned(params)) return false;
    std::memcpy(h_param_dst, &params, sizeof(params));
    out->d_params   = d_param_addr;
    out->grid       = Op::get_grid_shape(params);
    out->block      = Op::get_block_shape();
    out->smem_bytes = Op::SharedStorageSize;
    out->variant    = variant_id;
    out->epilogue   = Mode;
    return true;
}

template <typename Spec>
inline void launch_spec(const BakedHyperGemm& g, cudaStream_t stream) {
    hyper_mxfp4_kernel<Spec><<<g.grid, g.block, g.smem_bytes, stream>>>(
        static_cast<const typename Spec::Params*>(g.d_params));
}

inline void launch_baked_dispatch(const BakedHyperGemm& g, cudaStream_t stream) {
    if (g.epilogue == EpilogueMode::Bias) {
        switch (g.variant) {
            case 1:  launch_spec<Spec1_Bias>(g, stream); break;
            case 2:  launch_spec<Spec2_Bias>(g, stream); break;
            case 3:  launch_spec<Spec3_Bias>(g, stream); break;
            case 4:  launch_spec<Spec4_Bias>(g, stream); break;
            default: launch_spec<Spec0_Bias>(g, stream); break;
        }
    } else if (g.epilogue == EpilogueMode::BiasRes) {
        switch (g.variant) {
            case 1:  launch_spec<Spec1_Res>(g, stream); break;
            case 2:  launch_spec<Spec2_Res>(g, stream); break;
            case 3:  launch_spec<Spec3_Res>(g, stream); break;
            case 4:  launch_spec<Spec4_Res>(g, stream); break;
            default: launch_spec<Spec0_Res>(g, stream); break;
        }
    } else {
        switch (g.variant) {
            case 1:  launch_spec<Spec1_Plain>(g, stream); break;
            case 2:  launch_spec<Spec2_Plain>(g, stream); break;
            case 3:  launch_spec<Spec3_Plain>(g, stream); break;
            case 4:  launch_spec<Spec4_Plain>(g, stream); break;
            default: launch_spec<Spec0_Plain>(g, stream); break;
        }
    }
}

struct ScheduleCache {
    std::unordered_map<uint64_t, uint8_t> map;
    std::string header;
    bool initialized = false;
    bool no_cache    = false;

    static std::string build_device_header() {
        int dev = 0;
        cudaDeviceProp prop{};
        if (cudaGetDevice(&dev) != cudaSuccess || cudaGetDeviceProperties(&prop, dev) != cudaSuccess)
            return "# HYPER_SM120_GEMM_CACHE v9 unknown";
        std::string name(prop.name);
        for (char& ch : name) {
            if (!std::isalnum(static_cast<unsigned char>(ch))) ch = '_';
        }
        std::ostringstream oss;
        oss << "# HYPER_SM120_GEMM_CACHE v9 " << name
            << " sm" << prop.major << prop.minor
            << " sms" << prop.multiProcessorCount;
        return oss.str();
    }

    void init_once() {
        if (initialized) return;
        initialized = true;
        no_cache = env_flag_enabled("HYPER_NO_CACHE");
        const bool retune = env_flag_enabled("HYPER_RETUNE");
        header = build_device_header();
        if (no_cache || retune) return;

        std::ifstream ifs(kCacheFilename);
        if (!ifs) return;
        std::string first_line;
        if (!std::getline(ifs, first_line)) return;
        if (!first_line.empty() && first_line.back() == '\r') first_line.pop_back();
        if (first_line != header) return;

        int ep = 0, m = 0, n = 0, k = 0, v = 0;
        while (ifs >> ep >> m >> n >> k >> v) {
            if (ep >= 0 && ep <= 2 && m > 0 && n > 0 && k > 0 && v >= 0 && v < kNumVariants) {
                map[pack_shape_key(static_cast<EpilogueMode>(ep), m, n, k)] = static_cast<uint8_t>(v);
            }
        }
    }

    void save() const {
        if (no_cache) return;
        std::vector<uint64_t> keys;
        keys.reserve(map.size());
        for (const auto& kv : map) keys.push_back(kv.first);
        std::sort(keys.begin(), keys.end());

        std::ofstream ofs(kCacheFilename, std::ios::trunc);
        if (!ofs) return;
        ofs << header << '\n';
        for (uint64_t key : keys) {
            int ep = 0, m = 0, n = 0, k = 0;
            unpack_shape_key(key, ep, m, n, k);
            ofs << ep << ' ' << m << ' ' << n << ' ' << k << ' ' << int(map.at(key)) << '\n';
        }
    }
};

static ScheduleCache& schedule_cache() {
    static ScheduleCache c;
    c.init_once();
    return c;
}

template <typename Spec0, typename Spec1, typename Spec2, typename Spec3, typename Spec4, EpilogueMode Mode>
static uint8_t tune_mode_interleaved(
    const uint8_t* a, const uint8_t* sa,
    const uint8_t* w, const uint8_t* sw,
    const bf16* bias, const bf16* residual, bf16* y,
    int m, int n, int k, void* d_ws, size_t ws_bytes, cudaStream_t stream) {

    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(stream, &cap_status) == cudaSuccess &&
        cap_status != cudaStreamCaptureStatusNone) {
        return (m >= 256) ? 2 : 1;
    }

    const size_t slot = hyper_gemm_params_slot_bytes();
    uint8_t* d_tune_params = nullptr;
    if (cudaMalloc(reinterpret_cast<void**>(&d_tune_params), kNumVariants * slot) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }

    std::vector<uint8_t> h_params(kNumVariants * slot, 0);
    std::array<BakedHyperGemm, kNumVariants> bg{};
    std::array<bool, kNumVariants> valid{false, false, false, false, false};

    std::array<size_t, kNumVariants> need{
        ws_size_for<Spec0, Mode>(m, n, k),
        ws_size_for<Spec1, Mode>(m, n, k),
        (m >= 256) ? ws_size_for<Spec2, Mode>(m, n, k) : 0,
        (k >= 256) ? ws_size_for<Spec3, Mode>(m, n, k) : 0,
        (n >= 256) ? ws_size_for<Spec4, Mode>(m, n, k) : 0
    };
    size_t ws_off = 0;
    auto slice_ws = [&](int v, void*& ptr_out, size_t& avail_out) {
        const size_t aligned_need = align_up(need[v], 256);
        if (aligned_need == 0) {
            ptr_out   = d_ws;
            avail_out = ws_bytes;
        } else if (ws_off + aligned_need <= ws_bytes) {
            ptr_out   = static_cast<uint8_t*>(d_ws) + ws_off;
            avail_out = aligned_need;
            ws_off   += aligned_need;
        } else {
            ptr_out   = nullptr;
            avail_out = 0;
        }
    };

    void* ws[kNumVariants]{};
    size_t wb[kNumVariants]{};
    for (int v = 0; v < kNumVariants; ++v) slice_ws(v, ws[v], wb[v]);

    valid[0] = try_build_params<Spec0, Mode>(
        a, sa, w, sw, bias, residual, y, m, n, k, ws[0], wb[0],
        h_params.data() + 0 * slot, d_tune_params + 0 * slot, 0, &bg[0], stream);
    valid[1] = try_build_params<Spec1, Mode>(
        a, sa, w, sw, bias, residual, y, m, n, k, ws[1], wb[1],
        h_params.data() + 1 * slot, d_tune_params + 1 * slot, 1, &bg[1], stream);
    if (m >= 256) {
        valid[2] = try_build_params<Spec2, Mode>(
            a, sa, w, sw, bias, residual, y, m, n, k, ws[2], wb[2],
            h_params.data() + 2 * slot, d_tune_params + 2 * slot, 2, &bg[2], stream);
    }
    if (k >= 256) {
        valid[3] = try_build_params<Spec3, Mode>(
            a, sa, w, sw, bias, residual, y, m, n, k, ws[3], wb[3],
            h_params.data() + 3 * slot, d_tune_params + 3 * slot, 3, &bg[3], stream);
    }
    if (n >= 256) {
        valid[4] = try_build_params<Spec4, Mode>(
            a, sa, w, sw, bias, residual, y, m, n, k, ws[4], wb[4],
            h_params.data() + 4 * slot, d_tune_params + 4 * slot, 4, &bg[4], stream);
    }

    cudaMemcpyAsync(d_tune_params, h_params.data(), kNumVariants * slot, cudaMemcpyHostToDevice, stream);
    release_tma_fence_kernel<<<1, 1, 0, stream>>>();

    int valid_count = 0, single_valid = 0;
    for (int v = 0; v < kNumVariants; ++v) {
        if (!valid[v]) continue;
        launch_baked_dispatch(bg[v], stream);
        if (cudaStreamSynchronize(stream) != cudaSuccess) {
            cudaGetLastError();
            valid[v] = false;
        } else {
            ++valid_count;
            single_valid = v;
        }
    }

    if (valid_count <= 1) {
        cudaFree(d_tune_params);
        return static_cast<uint8_t>((valid_count == 1) ? single_valid : 0);
    }

    for (int r = 0; r < kWarmupRounds; ++r) {
        for (int s = 0; s < kNumVariants; ++s) {
            const int v = (r + s) % kNumVariants;
            if (valid[v]) launch_baked_dispatch(bg[v], stream);
        }
    }
    cudaStreamSynchronize(stream);

    cudaEvent_t e0 = nullptr, e1 = nullptr;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);

    std::array<std::vector<float>, kNumVariants> norm_ratios;
    for (int v = 0; v < kNumVariants; ++v) norm_ratios[v].reserve(kTimedRounds);

    for (int r = 0; r < kTimedRounds; ++r) {
        std::array<float, kNumVariants> ms_round{};
        float sum_ms = 0.0f;
        int ok_in_round = 0;
        bool round_failed = false;

        for (int s = 0; s < kNumVariants; ++s) {
            const int v = (r + s) % kNumVariants;
            if (!valid[v]) continue;
            cudaEventRecord(e0, stream);
            for (int it = 0; it < kInnerRepeats; ++it) {
                launch_baked_dispatch(bg[v], stream);
            }
            cudaEventRecord(e1, stream);
            if (cudaEventSynchronize(e1) != cudaSuccess) {
                cudaGetLastError();
                valid[v] = false;
                round_failed = true;
                break;
            }
            float elapsed = 0.0f;
            cudaEventElapsedTime(&elapsed, e0, e1);
            if (elapsed > 0.0f) {
                ms_round[v] = elapsed / float(kInnerRepeats);
                sum_ms += ms_round[v];
                ++ok_in_round;
            }
        }
        if (!round_failed && ok_in_round >= 2 && sum_ms > 0.0f) {
            const float mean_ms = sum_ms / float(ok_in_round);
            for (int v = 0; v < kNumVariants; ++v) {
                if (valid[v] && ms_round[v] > 0.0f) {
                    norm_ratios[v].push_back(ms_round[v] / mean_ms);
                }
            }
        }
    }

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaStreamSynchronize(stream);
    cudaFree(d_tune_params);

    int best_v = -1;
    float best_med = 1e9f;
    for (int v = 0; v < kNumVariants; ++v) {
        if (!valid[v] || norm_ratios[v].empty()) continue;
        auto& rv = norm_ratios[v];
        std::sort(rv.begin(), rv.end());
        const float med = rv[rv.size() / 2];
        if (med < best_med) {
            best_med = med;
            best_v   = v;
        }
    }
    return static_cast<uint8_t>((best_v >= 0) ? best_v : 0);
}

template <typename Spec0, typename Spec1, typename Spec2, typename Spec3, typename Spec4, EpilogueMode Mode>
static void bake_mode(
    const uint8_t* a, const uint8_t* sa,
    const uint8_t* w, const uint8_t* sw,
    const bf16* bias, const bf16* residual, bf16* y,
    int m, int n, int k, void* d_ws, size_t ws_bytes,
    void* h_param_dst, void* d_param_addr,
    BakedHyperGemm* out, cudaStream_t stream) {

    const uint64_t key = pack_shape_key(Mode, m, n, k);
    auto& cache = schedule_cache();
    uint8_t best_v = 0;
    auto it = cache.map.find(key);
    if (it != cache.map.end()) {
        best_v = it->second;
    } else {
        best_v = tune_mode_interleaved<Spec0, Spec1, Spec2, Spec3, Spec4, Mode>(
            a, sa, w, sw, bias, residual, y, m, n, k, d_ws, ws_bytes, stream);
        cache.map.emplace(key, best_v);
        cache.save();
    }

    bool ok = false;
    if (best_v == 1) {
        ok = try_build_params<Spec1, Mode>(
            a, sa, w, sw, bias, residual, y, m, n, k, d_ws, ws_bytes, h_param_dst, d_param_addr, 1, out, stream);
    } else if (best_v == 2) {
        ok = try_build_params<Spec2, Mode>(
            a, sa, w, sw, bias, residual, y, m, n, k, d_ws, ws_bytes, h_param_dst, d_param_addr, 2, out, stream);
    } else if (best_v == 3) {
        ok = try_build_params<Spec3, Mode>(
            a, sa, w, sw, bias, residual, y, m, n, k, d_ws, ws_bytes, h_param_dst, d_param_addr, 3, out, stream);
    } else if (best_v == 4) {
        ok = try_build_params<Spec4, Mode>(
            a, sa, w, sw, bias, residual, y, m, n, k, d_ws, ws_bytes, h_param_dst, d_param_addr, 4, out, stream);
    }
    if (!ok) {
        ok = try_build_params<Spec0, Mode>(
            a, sa, w, sw, bias, residual, y, m, n, k, d_ws, ws_bytes, h_param_dst, d_param_addr, 0, out, stream);
        if (!ok) throw std::runtime_error("[HyperSM120] Unsupported baked MXFP4 GEMM shape");
    }
}

template <typename Spec, EpilogueMode Mode>
static void run_immediate_mode(
    const uint8_t* a, const uint8_t* sa,
    const uint8_t* w, const uint8_t* sw,
    const bf16* bias, const bf16* residual, bf16* y,
    int m, int n, int k, void* work, size_t bytes, cudaStream_t stream) {
    using Op = typename Spec::Op;
    auto args = make_args<Spec, Mode>(a, sa, w, sw, bias, residual, y, m, n, k);
    const size_t offset = hyper_gemm_params_slot_bytes();
    if (offset + Op::get_workspace_size(args) > bytes || (uintptr_t(work) & 127))
        throw std::runtime_error("[HyperSM120] Invalid SM120a immediate GEMM scratch size or alignment");
    if (!Op::can_implement(args))
        throw std::runtime_error("[HyperSM120] Unsupported immediate MXFP4 GEMM shape");
    void* ws = static_cast<uint8_t*>(work) + offset;
    if (Op::initialize_workspace(args, ws, stream) != cutlass::Status::kSuccess)
        throw std::runtime_error("[HyperSM120] CUTLASS workspace init failed");
    auto params = Op::to_underlying_arguments(args, ws);
    if (!tma_aligned(params))
        throw std::runtime_error("[HyperSM120] Unaligned CUTLASS SM120 TMA offsets");
    Payload<typename Spec::Params> payload;
    std::memcpy(payload.u, &params, sizeof(params));
    publish_one<typename Spec::Params><<<1, 1, 0, stream>>>(payload, static_cast<uint4*>(work));
    hyper_mxfp4_kernel<Spec><<<Op::get_grid_shape(params), Op::get_block_shape(), Op::SharedStorageSize, stream>>>(
        static_cast<const typename Spec::Params*>(work));
    cuda_check(cudaGetLastError(), "hyper_gemm_immediate");
}

} // namespace gemm_evt

size_t hyper_gemm_params_slot_bytes() {
    const size_t mx_sz = std::max({
        sizeof(gemm_evt::Spec0_Plain::Params), sizeof(gemm_evt::Spec1_Plain::Params),
        sizeof(gemm_evt::Spec2_Plain::Params), sizeof(gemm_evt::Spec3_Plain::Params), sizeof(gemm_evt::Spec4_Plain::Params),
        sizeof(gemm_evt::Spec0_Bias::Params),  sizeof(gemm_evt::Spec1_Bias::Params),
        sizeof(gemm_evt::Spec2_Bias::Params),  sizeof(gemm_evt::Spec3_Bias::Params),  sizeof(gemm_evt::Spec4_Bias::Params),
        sizeof(gemm_evt::Spec0_Res::Params),   sizeof(gemm_evt::Spec1_Res::Params),
        sizeof(gemm_evt::Spec2_Res::Params),   sizeof(gemm_evt::Spec3_Res::Params),   sizeof(gemm_evt::Spec4_Res::Params)
    });
    return align_up(mx_sz, 256);
}

size_t hyper_gemm_max_workspace_bytes(int m, int n, int k) {
    return std::max({
        gemm_evt::ws_size_for<gemm_evt::Spec0_Plain, EpilogueMode::Plain>(m, n, k),
        gemm_evt::ws_size_for<gemm_evt::Spec1_Plain, EpilogueMode::Plain>(m, n, k),
        gemm_evt::ws_size_for<gemm_evt::Spec2_Plain, EpilogueMode::Plain>(m, n, k),
        gemm_evt::ws_size_for<gemm_evt::Spec3_Plain, EpilogueMode::Plain>(m, n, k),
        gemm_evt::ws_size_for<gemm_evt::Spec4_Plain, EpilogueMode::Plain>(m, n, k),
        gemm_evt::ws_size_for<gemm_evt::Spec0_Bias,  EpilogueMode::Bias>(m, n, k),
        gemm_evt::ws_size_for<gemm_evt::Spec1_Bias,  EpilogueMode::Bias>(m, n, k),
        gemm_evt::ws_size_for<gemm_evt::Spec2_Bias,  EpilogueMode::Bias>(m, n, k),
        gemm_evt::ws_size_for<gemm_evt::Spec3_Bias,  EpilogueMode::Bias>(m, n, k),
        gemm_evt::ws_size_for<gemm_evt::Spec4_Bias,  EpilogueMode::Bias>(m, n, k),
        gemm_evt::ws_size_for<gemm_evt::Spec0_Res,   EpilogueMode::BiasRes>(m, n, k),
        gemm_evt::ws_size_for<gemm_evt::Spec1_Res,   EpilogueMode::BiasRes>(m, n, k),
        gemm_evt::ws_size_for<gemm_evt::Spec2_Res,   EpilogueMode::BiasRes>(m, n, k),
        gemm_evt::ws_size_for<gemm_evt::Spec3_Res,   EpilogueMode::BiasRes>(m, n, k),
        gemm_evt::ws_size_for<gemm_evt::Spec4_Res,   EpilogueMode::BiasRes>(m, n, k)
    });
}

void hyper_gemm_init_device() {
    gemm_evt::init_spec_smem<gemm_evt::Spec0_Plain>();
    gemm_evt::init_spec_smem<gemm_evt::Spec1_Plain>();
    gemm_evt::init_spec_smem<gemm_evt::Spec2_Plain>();
    gemm_evt::init_spec_smem<gemm_evt::Spec3_Plain>();
    gemm_evt::init_spec_smem<gemm_evt::Spec4_Plain>();

    gemm_evt::init_spec_smem<gemm_evt::Spec0_Bias>();
    gemm_evt::init_spec_smem<gemm_evt::Spec1_Bias>();
    gemm_evt::init_spec_smem<gemm_evt::Spec2_Bias>();
    gemm_evt::init_spec_smem<gemm_evt::Spec3_Bias>();
    gemm_evt::init_spec_smem<gemm_evt::Spec4_Bias>();

    gemm_evt::init_spec_smem<gemm_evt::Spec0_Res>();
    gemm_evt::init_spec_smem<gemm_evt::Spec1_Res>();
    gemm_evt::init_spec_smem<gemm_evt::Spec2_Res>();
    gemm_evt::init_spec_smem<gemm_evt::Spec3_Res>();
    gemm_evt::init_spec_smem<gemm_evt::Spec4_Res>();
}

void hyper_gemm_immediate(
    const uint8_t* a, const uint8_t* sa,
    const uint8_t* w, const uint8_t* sw,
    const bf16* bias, const bf16* residual, bf16* y,
    EpilogueMode epilogue, int m, int n, int k,
    void* work, size_t work_bytes, cudaStream_t stream) {
    if (epilogue == EpilogueMode::Bias && bias) {
        gemm_evt::run_immediate_mode<gemm_evt::Spec0_Bias, EpilogueMode::Bias>(
            a, sa, w, sw, bias, nullptr, y, m, n, k, work, work_bytes, stream);
    } else if (epilogue == EpilogueMode::BiasRes && bias && residual) {
        gemm_evt::run_immediate_mode<gemm_evt::Spec0_Res, EpilogueMode::BiasRes>(
            a, sa, w, sw, bias, residual, y, m, n, k, work, work_bytes, stream);
    } else {
        gemm_evt::run_immediate_mode<gemm_evt::Spec0_Plain, EpilogueMode::Plain>(
            a, sa, w, sw, nullptr, nullptr, y, m, n, k, work, work_bytes, stream);
    }
}

void hyper_gemm_bake(
    const uint8_t* a, const uint8_t* sa,
    const uint8_t* w, const uint8_t* sw,
    const bf16* bias, const bf16* residual, bf16* y,
    EpilogueMode epilogue, int m, int n, int k,
    void* d_ws, size_t ws_bytes,
    void* h_param_dst, void* d_param_addr,
    BakedHyperGemm* out, cudaStream_t stream) {
    if (uintptr_t(d_param_addr) & 127)
        throw std::runtime_error("[HyperSM120] d_param_addr must be 128B aligned");

    if (epilogue == EpilogueMode::Bias && bias) {
        gemm_evt::bake_mode<
            gemm_evt::Spec0_Bias, gemm_evt::Spec1_Bias, gemm_evt::Spec2_Bias,
            gemm_evt::Spec3_Bias, gemm_evt::Spec4_Bias, EpilogueMode::Bias>(
            a, sa, w, sw, bias, nullptr, y, m, n, k, d_ws, ws_bytes, h_param_dst, d_param_addr, out, stream);
    } else if (epilogue == EpilogueMode::BiasRes && bias && residual) {
        gemm_evt::bake_mode<
            gemm_evt::Spec0_Res, gemm_evt::Spec1_Res, gemm_evt::Spec2_Res,
            gemm_evt::Spec3_Res, gemm_evt::Spec4_Res, EpilogueMode::BiasRes>(
            a, sa, w, sw, bias, residual, y, m, n, k, d_ws, ws_bytes, h_param_dst, d_param_addr, out, stream);
    } else {
        gemm_evt::bake_mode<
            gemm_evt::Spec0_Plain, gemm_evt::Spec1_Plain, gemm_evt::Spec2_Plain,
            gemm_evt::Spec3_Plain, gemm_evt::Spec4_Plain, EpilogueMode::Plain>(
            a, sa, w, sw, nullptr, nullptr, y, m, n, k, d_ws, ws_bytes, h_param_dst, d_param_addr, out, stream);
    }
}

void hyper_gemm_release_tma_fence(cudaStream_t stream) {
    gemm_evt::release_tma_fence_kernel<<<1, 1, 0, stream>>>();
    cuda_check(cudaGetLastError(), "hyper_gemm_release_tma_fence");
}

void hyper_gemm_launch_baked(const BakedHyperGemm& g, cudaStream_t stream) {
    gemm_evt::launch_baked_dispatch(g, stream);
}

} // namespace hyper