#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <omp.h>
#include <cuda_runtime.h>

#define CUDA_CHECK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
  fprintf(stderr, "CUDA error: %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); \
  exit(1); } } while (0)

inline float* alloc_f(size_t n) {
    size_t bytes = ((n * sizeof(float) + 63) / 64) * 64;
    return (float*)std::aligned_alloc(64, bytes);
}

inline void fill_rand(float* p, size_t n, unsigned seed, float lo, float hi) {
    std::mt19937 g(seed);
    std::uniform_real_distribution<float> d(lo, hi);
    for (size_t i = 0; i < n; i++) p[i] = d(g);
}

inline double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

template <class F>
double bench_cpu_ms(F&& f, int warmup, int runs) {
    for (int i = 0; i < warmup; i++) f();
    std::vector<double> t;
    for (int i = 0; i < runs; i++) {
        auto s = std::chrono::steady_clock::now();
        f();
        auto e = std::chrono::steady_clock::now();
        t.push_back(std::chrono::duration<double, std::milli>(e - s).count());
    }
    return median(t);
}

template <class F>
double bench_cuda_ms(F&& f, int warmup, int runs) {
    cudaEvent_t a, b;
    CUDA_CHECK(cudaEventCreate(&a));
    CUDA_CHECK(cudaEventCreate(&b));
    for (int i = 0; i < warmup; i++) f();
    CUDA_CHECK(cudaDeviceSynchronize());
    std::vector<double> t;
    for (int i = 0; i < runs; i++) {
        CUDA_CHECK(cudaEventRecord(a));
        f();
        CUDA_CHECK(cudaEventRecord(b));
        CUDA_CHECK(cudaEventSynchronize(b));
        float ms = 0;
        CUDA_CHECK(cudaEventElapsedTime(&ms, a, b));
        t.push_back(ms);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventDestroy(a));
    CUDA_CHECK(cudaEventDestroy(b));
    return median(t);
}

struct Err { double abs = 0, rel = 0; };
inline void upd(Err& e, double got, double ref, double eps) {
    double a = std::fabs(got - ref);
    e.abs = std::max(e.abs, a);
    e.rel = std::max(e.rel, a / std::max(std::fabs(ref), eps));
}

inline void emit(FILE* f, const char* kind, const char* ver, int th,
                 int M, int K, int N, double t_ms, double flops, double bytes, const Err& e) {
    fprintf(f, "%s,%s,%d,%d,%d,%d,%.6f,%.4f,%.4f,%.3e,%.3e\n",
            kind, ver, th, M, K, N, t_ms, flops / (t_ms * 1e6), bytes / (t_ms * 1e6), e.abs, e.rel);
    fflush(f);
    printf("%-8s %-13s th=%d  %5d x %5d x %5d  %10.4f ms  %9.2f GFLOPS  %8.2f GB/s  abs=%.1e rel=%.1e\n",
           kind, ver, th, M, K, N, t_ms, flops / (t_ms * 1e6), bytes / (t_ms * 1e6), e.abs, e.rel);
}
