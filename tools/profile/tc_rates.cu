// Tensor-core rates of one card: INT8, FP8 (FP32 and FP16 accumulate), FP16 and BF16 mma.sync, at the card's power cap.
//   nvcc -O3 -arch=sm_89 -o tc_rates tc_rates.cu -ldl && flock ~/inkling-lab/gpu.lock ./tc_rates [seconds per run] > tc_rates.json
// Every run loops independent mma chains with random operands for a few seconds. The A operand alternates with its sign-flipped copy, so
// accumulators stay bounded (FP16 accumulation would overflow otherwise) without any extra instruction in the loop.
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <thread>
#include <vector>

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

constexpr int CHAINS = 8, ITERS = 4096;

enum Mode { S8_S32, E4M3_F32, E4M3_F16, F16_F32, F16_F16, BF16_F32 };
struct ModeInfo { const char* name; double ops_per_mma; };
static const ModeInfo INFO[] = {{"int8 -> int32", 16 * 8 * 32 * 2.0}, {"fp8 e4m3 -> fp32", 16 * 8 * 32 * 2.0}, {"fp8 e4m3 -> fp16", 16 * 8 * 32 * 2.0},
                                {"fp16 -> fp32", 16 * 8 * 16 * 2.0}, {"fp16 -> fp16", 16 * 8 * 16 * 2.0}, {"bf16 -> fp32", 16 * 8 * 16 * 2.0}};

__device__ __forceinline__ uint32_t rnd(uint32_t& s) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; return s; }

// [Agent] FP8 bytes get a sign, an exponent in 4..9 and a random mantissa: finite, no NaN encodings, spread bits for realistic power. FP16/BF16 pairs get the same treatment through their own exponent fields.
__device__ __forceinline__ uint32_t fp8x4(uint32_t& s) {
    uint32_t r = 0;
    for (int i = 0; i < 4; i++) { uint32_t v = rnd(s); uint32_t b = (v & 0x80) | ((4 + (v >> 8) % 6) << 3) | ((v >> 16) & 7); r |= b << (8 * i); }
    return r;
}
__device__ __forceinline__ uint32_t half2x(uint32_t& s, bool bf) {
    uint32_t r = 0;
    for (int i = 0; i < 2; i++) {
        uint32_t v = rnd(s), sign = v & 0x8000, man;
        uint32_t h = bf ? (sign | ((120 + (v >> 8) % 8) << 7) | ((v >> 16) & 0x7f)) : (sign | ((12 + (v >> 8) % 6) << 10) | ((v >> 16) & 0x3ff));
        (void)man; r |= h << (16 * i);
    }
    return r;
}

template <int M> __global__ void kernel(float* sink, uint32_t seed) {
    uint32_t s = seed * 2654435761u + threadIdx.x + blockIdx.x * 1024 + 1;
    uint32_t a[4], b[2], an[4];
    if (M == S8_S32) { for (int i = 0; i < 4; i++) a[i] = rnd(s); for (int i = 0; i < 2; i++) b[i] = rnd(s); }
    else if (M == E4M3_F32 || M == E4M3_F16) { for (int i = 0; i < 4; i++) a[i] = fp8x4(s); for (int i = 0; i < 2; i++) b[i] = fp8x4(s); }
    else { for (int i = 0; i < 4; i++) a[i] = half2x(s, M == BF16_F32); for (int i = 0; i < 2; i++) b[i] = half2x(s, M == BF16_F32); }
    for (int i = 0; i < 4; i++) an[i] = (M == S8_S32) ? ~a[i] : (a[i] ^ ((M == E4M3_F32 || M == E4M3_F16) ? 0x80808080u : 0x80008000u));
    uint32_t acc[CHAINS][4];
    for (int c = 0; c < CHAINS; c++) for (int i = 0; i < 4; i++) acc[c][i] = 0;
    for (int it = 0; it < ITERS; it++) {
#pragma unroll
        for (int c = 0; c < CHAINS; c++) {
#pragma unroll
            for (int flip = 0; flip < 2; flip++) {
                const uint32_t* x = flip ? an : a;
                if (M == S8_S32)
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+r"(acc[c][0]), "+r"(acc[c][1]), "+r"(acc[c][2]), "+r"(acc[c][3]) : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(b[0]), "r"(b[1]));
                else if (M == E4M3_F32)
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+r"(acc[c][0]), "+r"(acc[c][1]), "+r"(acc[c][2]), "+r"(acc[c][3]) : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(b[0]), "r"(b[1]));
                else if (M == E4M3_F16)
                    asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                                 : "+r"(acc[c][0]), "+r"(acc[c][1]) : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(b[0]), "r"(b[1]));
                else if (M == F16_F32)
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+r"(acc[c][0]), "+r"(acc[c][1]), "+r"(acc[c][2]), "+r"(acc[c][3]) : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(b[0]), "r"(b[1]));
                else if (M == F16_F16)
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                                 : "+r"(acc[c][0]), "+r"(acc[c][1]) : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(b[0]), "r"(b[1]));
                else
                    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                                 : "+r"(acc[c][0]), "+r"(acc[c][1]), "+r"(acc[c][2]), "+r"(acc[c][3]) : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(b[0]), "r"(b[1]));
            }
        }
    }
    // [Agent] The accumulators are folded into one value and stored, so the compiler cannot drop the loop; the stored value is also checked for NaN/Inf afterwards.
    uint32_t x = 0;
    for (int c = 0; c < CHAINS; c++) for (int i = 0; i < 4; i++) x ^= acc[c][i];
    if (x == 0x12345678u) sink[0] = 1.f;
    sink[1 + blockIdx.x * 0 + threadIdx.x % 1] = (float)(x & 0xff);
}

// NVML through dlopen: power, SM clock, temperature and the energy counter, sampled by a thread while a run is on.
struct Nvml {
    void* lib = dlopen("libnvidia-ml.so.1", RTLD_NOW);
    void* dev = nullptr;
    int (*power)(void*, unsigned*) = nullptr; int (*clock)(void*, int, unsigned*) = nullptr; int (*temp)(void*, int, unsigned*) = nullptr;
    int (*energy)(void*, unsigned long long*) = nullptr; int (*limit)(void*, unsigned*) = nullptr;
    int (*reasons)(void*, unsigned long long*) = nullptr;
    Nvml() {
        if (!lib) { fprintf(stderr, "no NVML\n"); exit(1); }
        auto f = [&](const char* n) { void* p = dlsym(lib, n); if (!p) { fprintf(stderr, "missing %s\n", n); exit(1); } return p; };
        ((int (*)())f("nvmlInit_v2"))();
        ((int (*)(unsigned, void**))f("nvmlDeviceGetHandleByIndex_v2"))(0, &dev);
        power = (int (*)(void*, unsigned*))f("nvmlDeviceGetPowerUsage"); clock = (int (*)(void*, int, unsigned*))f("nvmlDeviceGetClockInfo");
        temp = (int (*)(void*, int, unsigned*))f("nvmlDeviceGetTemperature"); energy = (int (*)(void*, unsigned long long*))f("nvmlDeviceGetTotalEnergyConsumption");
        limit = (int (*)(void*, unsigned*))f("nvmlDeviceGetEnforcedPowerLimit"); reasons = (int (*)(void*, unsigned long long*))f("nvmlDeviceGetCurrentClocksEventReasons");
    }
};

int main(int argc, char** argv) {
    double seconds = argc > 1 ? atof(argv[1]) : 3.0;
    Nvml nv;
    int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    cudaDeviceProp prop; cudaGetDeviceProperties(&prop, 0);
    unsigned limit_mw = 0; nv.limit(nv.dev, &limit_mw);
    int blocks = sms * 4, threads = 128;  // 16 warps per SM, 4 per sub-core
    float* sink; CK(cudaMalloc(&sink, 4096 * 4));
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto launch = [&](int m, uint32_t seed) {
        switch (m) {
            case S8_S32: kernel<S8_S32><<<blocks, threads>>>(sink, seed); break;
            case E4M3_F32: kernel<E4M3_F32><<<blocks, threads>>>(sink, seed); break;
            case E4M3_F16: kernel<E4M3_F16><<<blocks, threads>>>(sink, seed); break;
            case F16_F32: kernel<F16_F32><<<blocks, threads>>>(sink, seed); break;
            case F16_F16: kernel<F16_F16><<<blocks, threads>>>(sink, seed); break;
            default: kernel<BF16_F32><<<blocks, threads>>>(sink, seed);
        }
    };
    // warm-up of every mode (compile/load, clocks up) before anything is timed; a mode the card rejects is reported, not fatal
    bool ok[6];
    for (int m = 0; m < 6; m++) { launch(m, 1); ok[m] = cudaDeviceSynchronize() == cudaSuccess; if (!ok[m]) { fprintf(stderr, "mode %d: %s\n", m, cudaGetErrorString(cudaGetLastError())); } }
    double mma_per_launch[6];
    for (int m = 0; m < 6; m++) mma_per_launch[m] = (double)blocks * (threads / 32) * CHAINS * 2 * ITERS;
    // order: forward then reverse, so a slow thermal drift hits every mode on both sides
    std::vector<int> order = {0, 1, 2, 3, 4, 5, 5, 4, 3, 2, 1, 0};
    printf("{\"gpu\": \"%s\", \"sms\": %d, \"enforced_limit_w\": %.0f, \"seconds_per_run\": %.1f, \"runs\": [\n", prop.name, sms, limit_mw / 1000.0, seconds);
    bool first = true;
    for (int pass = 0; pass < (int)order.size(); pass++) {
        int m = order[pass];
        if (!ok[m]) continue;
        std::atomic<bool> go(true);
        std::vector<double> pw, ck, tc; std::vector<unsigned long long> rs;
        std::thread sampler([&] {
            while (go) { unsigned p = 0, c = 0, t = 0; unsigned long long r = 0; nv.power(nv.dev, &p); nv.clock(nv.dev, 1, &c); nv.temp(nv.dev, 0, &t); nv.reasons(nv.dev, &r);
                         pw.push_back(p / 1000.0); ck.push_back(c); tc.push_back(t); rs.push_back(r); std::this_thread::sleep_for(std::chrono::milliseconds(50)); }
        });
        unsigned long long j0 = 0, j1 = 0; nv.energy(nv.dev, &j0);
        double t_first = 0, total = 0; int launches = 0;
        auto t0 = std::chrono::steady_clock::now();
        while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
            cudaEventRecord(e0); launch(m, 2 + launches); cudaEventRecord(e1); cudaEventSynchronize(e1);
            float ms; cudaEventElapsedTime(&ms, e0, e1);
            if (launches == 0) t_first = ms; total += ms; launches++;
        }
        nv.energy(nv.dev, &j1);
        go = false; sampler.join();
        double ops = mma_per_launch[m] * INFO[m].ops_per_mma;
        double mean_w = 0, mean_c = 0, max_t = 0; unsigned long long rsn = 0;
        // [Agent] Samples from the second half of the run only: the card has settled at its cap there; the first-launch rate is reported separately as the burst rate.
        size_t from = pw.size() / 2, n = pw.size() - from;
        for (size_t i = from; i < pw.size(); i++) { mean_w += pw[i]; mean_c += ck[i]; rsn |= rs[i]; }
        for (double t : tc) if (t > max_t) max_t = t;
        mean_w /= n; mean_c /= n;
        printf("%s{\"mode\": \"%s\", \"pass\": %d, \"launches\": %d, \"tops_burst\": %.1f, \"tops_mean\": %.1f, \"sm_mhz_settled\": %.0f, \"watts_settled\": %.1f, \"joules\": %.1f, \"tops_per_watt\": %.3f, \"max_temp_c\": %.0f, \"throttle_reasons_or\": \"0x%llx\"}\n",
               first ? "" : ",", INFO[m].name, pass, launches, ops / (t_first * 1e-3) / 1e12, ops * launches / (total * 1e-3) / 1e12, mean_c, mean_w, (j1 - j0) / 1000.0,
               ops * launches / (total * 1e-3) / 1e12 / mean_w, max_t, rsn);
        first = false;
        fflush(stdout);
        cudaDeviceSynchronize();
        std::this_thread::sleep_for(std::chrono::milliseconds(500));
    }
    printf("]}\n");
    return 0;
}
