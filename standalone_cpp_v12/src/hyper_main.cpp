// ============================================================================
// HyperSM120 — Clean-Slate ~30 ms SD1.5 Runtime for RTX 5060 (SM120a / GB206)
// File 5 of 5: hyper_main.cpp
//
// Standalone Zero-Python CLI, Benchmark, Determinism Verifier & Interactive Loop
// Links with: hyper_nvfp4_attn.cu, hyper_gemm_evt.cu, hyper_unet_graph.cu
// Reuses:     hyper_sm120_core.h, tiny_png.h (plus clip_tokenizer.h & safetensors.h
//             inside hyper_unet_graph.cu)
// ============================================================================

#include "hyper_sm120_core.h"
#include "tiny_png.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace hyper {
class HyperEngine;
HyperEngine*   hyper_engine_create();
void           hyper_engine_destroy(HyperEngine* eng);
void           hyper_engine_load(HyperEngine* eng, const std::string& root_dir);
const uint8_t* hyper_engine_generate(HyperEngine* eng, const HyperRunConfig& cfg, HyperTimings* out_timings);
} // namespace hyper

namespace {

struct EngineGuard {
    hyper::HyperEngine* ptr = nullptr;
    EngineGuard() : ptr(hyper::hyper_engine_create()) {}
    ~EngineGuard() { if (ptr) hyper::hyper_engine_destroy(ptr); }
    EngineGuard(const EngineGuard&) = delete;
    EngineGuard& operator=(const EngineGuard&) = delete;
};

const char* schedule_mode_name(hyper::ScheduleMode m) {
    switch (m) {
        case hyper::ScheduleMode::DeepCache4Step: return "deepcache";
        case hyper::ScheduleMode::Fast2StepCfg1:  return "fast2";
        case hyper::ScheduleMode::OneStepTurbo:   return "turbo1";
        case hyper::ScheduleMode::ExactFull4Step: return "exact";
    }
    return "unknown";
}

hyper::ScheduleMode parse_schedule_mode(const std::string& s) {
    if (s == "deepcache" || s == "dc")    return hyper::ScheduleMode::DeepCache4Step;
    if (s == "fast2"     || s == "2step") return hyper::ScheduleMode::Fast2StepCfg1;
    if (s == "turbo1"    || s == "1step") return hyper::ScheduleMode::OneStepTurbo;
    if (s == "exact"     || s == "full")  return hyper::ScheduleMode::ExactFull4Step;
    throw std::invalid_argument("Unknown --mode '" + s + "' (expected: deepcache, fast2, turbo1, exact)");
}

void print_usage() {
    std::cout
        << "hyper_sm120.exe - V12 SM120a shared CFG prefix SD1.5 runtime\n"
        << "Usage:\n"
        << "  hyper_sm120.exe --prompt \"A ceramic teapot on a wooden table\" [options]\n"
        << "  hyper_sm120.exe --interactive [options]\n"
        << "Options:\n"
        << "  --root <dir>           Model root folder (default: .)\n"
        << "  --prompt <text>        Positive prompt\n"
        << "  --negative <text>      Negative prompt (default: empty)\n"
        << "  --mode <name>          Schedule mode: deepcache | fast2 | turbo1 | exact (default: exact)\n"
        << "  --steps <N>            LCM steps 1..50 (default: 4)\n"
        << "  --guidance <F>         CFG scale (alias: --cfg, default: 1.2)\n"
        << "  --cache-branch <0|1>   DeepCache branch: 0=fastest (~11% outer), 1=balanced (~28% outer, default: 1)\n"
        << "  --cache-interval <N>   DeepCache full-trunk refresh interval (default: 2)\n"
        << "  --seed <N>             RNG seed (default: 7003)\n"
        << "  --width <W>            Multiple of 64 (default: 512)\n"
        << "  --height <H>           Multiple of 64 (default: 512)\n"
        << "  --output <path>        Output PNG path (default: output/hyper_sm120.png)\n"
        << "  --warmup <N>           Warmup iterations (default: 0)\n"
        << "  --repeat <N>           Timed iterations (default: 1)\n"
        << "  --verify-replays <N>   Verify all N RGB buffers match the first render byte-for-byte\n"
        << "  --no-graph             Disable whole-pipeline CUDA Graph capture\n"
        << "  --interactive          Keep weights + CUDA Graph resident across prompts\n"
        << "Environment:\n"
        << "  HYPER_RETUNE=1         Ignore hyper_sm120_gemm_cache.txt and re-tune CUTLASS schedules\n"
        << "  HYPER_NO_CACHE=1       Disable reading/writing hyper_sm120_gemm_cache.txt\n";
}

void save_rgb_png(const std::string& out_path, int w, int h, const uint8_t* rgb, float* png_ms_out = nullptr) {
    const fs::path p(out_path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path());
    const auto t0 = std::chrono::high_resolution_clock::now();
    sd15::write_png_rgb(p.string(), w, h, rgb);
    const auto t1 = std::chrono::high_resolution_clock::now();
    if (png_ms_out) {
        *png_ms_out = std::chrono::duration<float, std::milli>(t1 - t0).count();
    }
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::string root = ".";
        std::string output = "output/hyper_sm120.png";
        hyper::HyperRunConfig cfg;
        cfg.schedule_mode = hyper::ScheduleMode::ExactFull4Step;
        int warmup = 0, repeat = 1, verify = 0;
        bool interactive = false;

        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            auto next = [&]() -> std::string {
                if (i + 1 >= argc) throw std::runtime_error("Missing value for " + a);
                return argv[++i];
            };
            if (a == "--help" || a == "-h")      { print_usage(); return 0; }
            else if (a == "--root")              root = next();
            else if (a == "--prompt")            cfg.prompt = next();
            else if (a == "--negative")          cfg.negative = next();
            else if (a == "--mode")              cfg.schedule_mode = parse_schedule_mode(next());
            else if (a == "--steps")             cfg.steps = std::stoi(next());
            else if (a == "--guidance" || a == "--cfg") cfg.guidance = std::stof(next());
            else if (a == "--cache-branch")      cfg.cache_branch = std::stoi(next());
            else if (a == "--cache-interval")    cfg.cache_interval = std::stoi(next());
            else if (a == "--seed")              cfg.seed = std::stoull(next());
            else if (a == "--width")             cfg.width = std::stoi(next());
            else if (a == "--height")            cfg.height = std::stoi(next());
            else if (a == "--output")            output = next();
            else if (a == "--warmup")            warmup = std::stoi(next());
            else if (a == "--repeat")            repeat = std::stoi(next());
            else if (a == "--verify-replays") {
                verify = std::stoi(next());
                if (verify < 1) throw std::invalid_argument("--verify-replays requires N >= 1");
            }
            else if (a == "--no-graph")          cfg.use_cuda_graph = false;
            else if (a == "--interactive")       interactive = true;
            else throw std::runtime_error("Unknown option: " + a);
        }

        if (cfg.cache_branch < 0 || cfg.cache_branch > 1)
            throw std::invalid_argument("--cache-branch must be 0 or 1");
        if (cfg.cache_interval < 1)
            throw std::invalid_argument("--cache-interval must be >= 1");
        if (warmup < 0 || repeat < 1 || (verify && (warmup || repeat != 1)))
            throw std::invalid_argument("Use --verify-replays N alone or --warmup W --repeat R (W >= 0, R >= 1)");
        if (!interactive && cfg.prompt.empty()) {
            print_usage();
            return 1;
        }

        const auto t_load0 = std::chrono::high_resolution_clock::now();
        EngineGuard engine;
        hyper::hyper_engine_load(engine.ptr, root);
        const auto t_load1 = std::chrono::high_resolution_clock::now();
        const float load_ms = std::chrono::duration<float, std::milli>(t_load1 - t_load0).count();

        int dev = 0;
        cudaDeviceProp prop{};
        cudaGetDevice(&dev);
        cudaGetDeviceProperties(&prop, dev);
        std::printf(
            "[HyperSM120] %s (sm_%d%d, %d SMs) | NVFP4 Attn + MXFP4 EVT + DWD | mode=%s (branch=%d int=%d) | graph=%s | cold load: %.1f ms\n",
            prop.name, prop.major, prop.minor, prop.multiProcessorCount,
            schedule_mode_name(cfg.schedule_mode), cfg.cache_branch, cfg.cache_interval,
            cfg.use_cuda_graph ? "on" : "off", load_ms);
        std::fflush(stdout);

        auto run_one = [&](const std::string& out_path) {
            if (verify > 0) {
                const uint8_t* first = hyper::hyper_engine_generate(engine.ptr, cfg, nullptr);
                const size_t count = size_t(cfg.height) * cfg.width * 3;
                const std::vector<uint8_t> baseline(first, first + count);
                save_rgb_png(out_path, cfg.width, cfg.height, baseline.data());

                for (int n = 1; n < verify; ++n) {
                    const uint8_t* actual = hyper::hyper_engine_generate(engine.ptr, cfg, nullptr);
                    if (std::memcmp(baseline.data(), actual, count) != 0) {
                        size_t i = 0;
                        while (i < count && actual[i] == baseline[i]) ++i;
                        const std::string diff = out_path + ".mismatch.png";
                        save_rgb_png(diff, cfg.width, cfg.height, actual);
                        throw std::runtime_error(
                            "RGB mismatch on render " + std::to_string(n + 1) +
                            " at byte " + std::to_string(i) + " (saved " + diff + ")");
                    }
                }
                std::printf("[verify] %d renders, %d byte comparisons passed | %s\n",
                            verify, verify - 1, out_path.c_str());
                std::fflush(stdout);
                return;
            }

            std::vector<float> gpu_ms, wall_ms;
            gpu_ms.reserve(repeat);
            wall_ms.reserve(repeat);
            const uint8_t* rgb = nullptr;
            hyper::HyperTimings tm{};

            for (int r = 0; r < warmup + repeat; ++r) {
                rgb = hyper::hyper_engine_generate(engine.ptr, cfg, &tm);
                const char* tag = (r < warmup) ? "warmup" : "run";
                std::printf("[%s %d] clip_kv=%.2f ms | graph_gpu=%.2f ms | wall_to_rgb=%.2f ms\n",
                            tag, r + 1, tm.clip_kv_ms, tm.graph_gpu_ms, tm.wall_rgb_ms);
                std::fflush(stdout);
                if (r >= warmup) {
                    gpu_ms.push_back(tm.graph_gpu_ms);
                    wall_ms.push_back(tm.wall_rgb_ms);
                }
            }

            std::sort(gpu_ms.begin(), gpu_ms.end());
            std::sort(wall_ms.begin(), wall_ms.end());
            const float min_gpu  = gpu_ms.front();
            const float med_gpu  = gpu_ms[gpu_ms.size() / 2];
            const float max_gpu  = gpu_ms.back();
            const float min_wall = wall_ms.front();
            const float med_wall = wall_ms[wall_ms.size() / 2];
            const float max_wall = wall_ms.back();

            float png_ms = 0.0f;
            save_rgb_png(out_path, cfg.width, cfg.height, rgb, &png_ms);

            std::printf(
                "[summary] graph_gpu: min=%.2f med=%.2f max=%.2f ms (%.1f FPS med / %.1f FPS peak) | "
                "wall_to_rgb: min=%.2f med=%.2f max=%.2f ms | png=%.2f ms | saved %s\n",
                min_gpu, med_gpu, max_gpu,
                1000.0f / std::max(med_gpu, 0.01f),
                1000.0f / std::max(min_gpu, 0.01f),
                min_wall, med_wall, max_wall, png_ms, out_path.c_str());
            std::fflush(stdout);
        };

        if (!interactive) {
            run_one(output);
            return 0;
        }

        std::printf(
            "Interactive mode ready. Type a prompt, or:\n"
            "  :seed N | :steps N | :cfg F | :mode deepcache|fast2|turbo1|exact | :branch 0|1 | :interval N | :quit\n");
        std::fflush(stdout);

        int counter = 0;
        std::string line;
        while (true) {
            std::printf("Hyper > ");
            std::fflush(stdout);
            if (!std::getline(std::cin, line)) break;
            while (!line.empty() && (line.back() == '\r' || line.back() == '\n' || line.back() == ' '))
                line.pop_back();
            if (line.empty()) continue;
            if (line == ":quit" || line == ":q") break;
            if (line.rfind(":seed ", 0) == 0) {
                cfg.seed = std::stoull(line.substr(6));
                std::printf("Seed=%llu\n", static_cast<unsigned long long>(cfg.seed));
                continue;
            }
            if (line.rfind(":steps ", 0) == 0) {
                cfg.steps = std::stoi(line.substr(7));
                std::printf("Steps=%d\n", cfg.steps);
                continue;
            }
            if (line.rfind(":cfg ", 0) == 0) {
                cfg.guidance = std::stof(line.substr(5));
                std::printf("CFG=%.2f\n", cfg.guidance);
                continue;
            }
            if (line.rfind(":mode ", 0) == 0) {
                cfg.schedule_mode = parse_schedule_mode(line.substr(6));
                std::printf("Mode=%s\n", schedule_mode_name(cfg.schedule_mode));
                continue;
            }
            if (line.rfind(":branch ", 0) == 0) {
                cfg.cache_branch = std::stoi(line.substr(8));
                std::printf("CacheBranch=%d\n", cfg.cache_branch);
                continue;
            }
            if (line.rfind(":interval ", 0) == 0) {
                cfg.cache_interval = std::stoi(line.substr(10));
                std::printf("CacheInterval=%d\n", cfg.cache_interval);
                continue;
            }
            cfg.prompt = line;
            run_one("output/hyper_sm120_" + std::to_string(++counter) + ".png");
        }
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "[ERROR] %s\n", e.what());
        return 1;
    }
}
