#include "common.h"
using SmFn = void (*)(const float*, float*, int, int);

//Эталон (double)
void softmax_ref(const float* x, float* y, int M, int N) {
    #pragma omp parallel for
    for (int i = 0; i < M; i++) {
        const float* r = x + (size_t)i * N; float* o = y + (size_t)i * N;
        double mx = r[0];
        for (int j = 1; j < N; j++) mx = std::max(mx, (double)r[j]);
        double s = 0;
        for (int j = 0; j < N; j++) s += std::exp((double)r[j] - mx);
        for (int j = 0; j < N; j++) o[j] = (float)(std::exp((double)r[j] - mx) / s);
    }
}

//naive CPU
void softmax_naive(const float* x, float* y, int M, int N) {
    for (int i = 0; i < M; i++) {
        const float* r = x + (size_t)i * N; float* o = y + (size_t)i * N;
        float mx = r[0];
        for (int j = 1; j < N; j++) mx = r[j] > mx ? r[j] : mx;
        float s = 0.f;
        for (int j = 0; j < N; j++) { o[j] = expf(r[j] - mx); s += o[j]; }
        for (int j = 0; j < N; j++) o[j] /= s;
    }
}

//OpenMP
void softmax_omp(const float* x, float* y, int M, int N) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; i++) {
        const float* r = x + (size_t)i * N; float* o = y + (size_t)i * N;
        float mx = r[0];
        for (int j = 1; j < N; j++) mx = r[j] > mx ? r[j] : mx;
        float s = 0.f;
        for (int j = 0; j < N; j++) { o[j] = expf(r[j] - mx); s += o[j]; }
        for (int j = 0; j < N; j++) o[j] /= s;
    }
}

//OpenMP + векторизация
void softmax_omp_simd(const float* x, float* y, int M, int N) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < M; i++) {
        const float* __restrict__ r = x + (size_t)i * N;
        float* __restrict__ o = y + (size_t)i * N;
        float mx = -INFINITY;
        #pragma omp simd reduction(max:mx)
        for (int j = 0; j < N; j++) mx = r[j] > mx ? r[j] : mx;
        float s = 0.f;
        #pragma omp simd reduction(+:s)
        for (int j = 0; j < N; j++) { float e = expf(r[j] - mx); o[j] = e; s += e; }
        float inv = 1.f / s;
        #pragma omp simd
        for (int j = 0; j < N; j++) o[j] *= inv;
    }
}

//CUDA: один блок на строку
__device__ __forceinline__ float warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffff, v, o));
    return v;
}
__device__ __forceinline__ float warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down_sync(0xffffffff, v, o);
    return v;
}
template <bool IS_MAX>
__device__ float block_reduce(float v, float* red) {
    int lane = threadIdx.x & 31, wid = threadIdx.x >> 5;
    int nw = (blockDim.x + 31) >> 5;
    v = IS_MAX ? warp_max(v) : warp_sum(v);
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    v = (threadIdx.x < nw) ? red[threadIdx.x] : (IS_MAX ? -INFINITY : 0.f);
    if (wid == 0) {
        v = IS_MAX ? warp_max(v) : warp_sum(v);
        if (lane == 0) red[32] = v;
    }
    __syncthreads();
    return red[32];
}
__global__ void softmax_kernel(const float* __restrict__ x, float* __restrict__ y, int N) {
    __shared__ float red[33];
    const float* r = x + (size_t)blockIdx.x * N;
    float* o = y + (size_t)blockIdx.x * N;
    float mx = -INFINITY;
    for (int j = threadIdx.x; j < N; j += blockDim.x) mx = fmaxf(mx, r[j]);
    mx = block_reduce<true>(mx, red);
    float s = 0.f;
    for (int j = threadIdx.x; j < N; j += blockDim.x) s += expf(r[j] - mx);
    s = block_reduce<false>(s, red);
    float inv = 1.f / s;
    for (int j = threadIdx.x; j < N; j += blockDim.x) o[j] = expf(r[j] - mx) * inv;
}
void softmax_cuda(const float* dx, float* dy, int M, int N) {
    softmax_kernel<<<M, 256>>>(dx, dy, N);
}

int main(int argc, char** argv) {
    int maxth = argc > 1 ? atoi(argv[1]) : 2;
    FILE* f = fopen("softmax_results.csv", "w");
    fprintf(f, "kind,version,threads,M,K,N,t_ms,gflops,gbs,max_abs,max_rel\n");

    std::vector<std::pair<int,int>> sizes;
    for (int n : {128, 256, 512, 1024, 2048, 4096, 8192}) sizes.push_back({1024, n});
    for (int m : {128, 256, 512, 2048, 4096, 8192})       sizes.push_back({m, 1024});

    for (auto [M, N] : sizes) {
        size_t n = (size_t)M * N;
        float *x = alloc_f(n), *y = alloc_f(n), *ref = alloc_f(n);
        fill_rand(x, n, 42, -5.f, 5.f);
        softmax_ref(x, ref, M, N);
        double flops = 5.0 * M * N, bytes = 2.0 * M * N * 4;

        auto check = [&](const float* got) {
            Err e; for (size_t i = 0; i < n; i++) upd(e, got[i], ref[i], 1e-6); return e; };

        auto run_cpu = [&](const char* kind, const char* name, int th, SmFn fn) {
            omp_set_num_threads(th);
            memset(y, 0, n * sizeof(float));
            double t = bench_cpu_ms([&] { fn(x, y, M, N); }, 5, 21);
            emit(f, kind, name, th, M, 0, N, t, flops, bytes, check(y));
        };

        run_cpu("main", "naive", 1, softmax_naive);
        for (int th : {1, 2, 4}) run_cpu("main", "omp", th, softmax_omp);
        run_cpu("main", "omp_simd", maxth, softmax_omp_simd);

        if (M == 1024 && (N == 128 || N == 1024 || N == 8192))
            for (int th = 1; th <= maxth; th++) {
                run_cpu("scaling", "omp", th, softmax_omp);
                run_cpu("scaling", "omp_simd", th, softmax_omp_simd);
            }

        float *dx, *dy;
        CUDA_CHECK(cudaMalloc(&dx, n * 4)); CUDA_CHECK(cudaMalloc(&dy, n * 4));
        CUDA_CHECK(cudaMemcpy(dx, x, n * 4, cudaMemcpyHostToDevice));
        double t = bench_cuda_ms([&] { softmax_cuda(dx, dy, M, N); }, 10, 50);
        CUDA_CHECK(cudaMemcpy(y, dy, n * 4, cudaMemcpyDeviceToHost));
        emit(f, "main", "cuda", 0, M, 0, N, t, flops, bytes, check(y));
        cudaFree(dx); cudaFree(dy);
        free(x); free(y); free(ref);
    }
    fclose(f);
    return 0;
}
