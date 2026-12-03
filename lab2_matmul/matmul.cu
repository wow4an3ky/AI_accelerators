#include "common.h"
using MmFn = void (*)(const float*, const float*, float*, int, int, int);
// Первый int после указателей - число строк C, которое нужно посчитать (Mrows).

// ---------- 1. naive ----------
void mm_naive(const float* A, const float* B, float* C, int Mrows, int K, int N) {
    for (int i = 0; i < Mrows; i++)
        for (int j = 0; j < N; j++) {
            float acc = 0.f;
            for (int k = 0; k < K; k++) acc += A[(size_t)i * K + k] * B[(size_t)k * N + j];
            C[(size_t)i * N + j] = acc;
        }
}

// ---------- 2. OpenMP ----------
void mm_omp(const float* A, const float* B, float* C, int Mrows, int K, int N) {
    #pragma omp parallel for schedule(static)
    for (int i = 0; i < Mrows; i++)
        for (int j = 0; j < N; j++) {
            float acc = 0.f;
            for (int k = 0; k < K; k++) acc += A[(size_t)i * K + k] * B[(size_t)k * N + j];
            C[(size_t)i * N + j] = acc;
        }
}

// ---------- 3. OpenMP + SIMD + блочность ----------
void mm_omp_simd(const float* A, const float* B, float* C, int Mrows, int K, int N) {
    const int BI = 16, BK = 64, BJ = 256;
    #pragma omp parallel for schedule(static)
    for (int ib = 0; ib < Mrows; ib += BI) {
        int ie = std::min(ib + BI, Mrows);
        for (int i = ib; i < ie; i++) memset(C + (size_t)i * N, 0, N * sizeof(float));
        for (int kk = 0; kk < K; kk += BK)
            for (int jj = 0; jj < N; jj += BJ) {
                int ke = std::min(kk + BK, K), je = std::min(jj + BJ, N);
                for (int i = ib; i < ie; i++) {
                    float* __restrict__ c = C + (size_t)i * N;
                    for (int k = kk; k < ke; k++) {
                        float a = A[(size_t)i * K + k];
                        const float* __restrict__ b = B + (size_t)k * N;
                        #pragma omp simd
                        for (int j = jj; j < je; j++) c[j] += a * b[j];
                    }
                }
            }
    }
}

// ---------- 4. CUDA naive ----------
__global__ void k_naive(const float* A, const float* B, float* C, int M, int K, int N) {
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    float acc = 0.f;
    for (int k = 0; k < K; k++) acc += A[(size_t)row * K + k] * B[(size_t)k * N + col];
    C[(size_t)row * N + col] = acc;
}

// ---------- 5. CUDA shared memory ----------
#define TILE 32
__global__ void k_shared(const float* A, const float* B, float* C, int M, int K, int N) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];
    int tx = threadIdx.x, ty = threadIdx.y;
    int row = blockIdx.y * TILE + ty, col = blockIdx.x * TILE + tx;
    float acc = 0.f;
    for (int t = 0; t < K; t += TILE) {
        As[ty][tx] = A[(size_t)row * K + t + tx];
        Bs[ty][tx] = B[(size_t)(t + ty) * N + col];
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; k++) acc += As[ty][k] * Bs[k][tx];
        __syncthreads();
    }
    C[(size_t)row * N + col] = acc;
}

// ---------- 6. CUDA register blocking ----------
// Блок 16x16 потоков считает плитку C 64x64; каждый поток - 4x4 элемента в регистрах.
#define BM 64
#define BN 64
#define BK_ 16
#define TM 4
#define TN 4
__global__ void k_regblock(const float* A, const float* B, float* C, int M, int K, int N) {
    __shared__ float As[BK_][BM];
    __shared__ float Bs[BK_][BN];
    int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
    int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    float acc[TM][TN] = {};
    float ra[TM], rb[TN];
    for (int k0 = 0; k0 < K; k0 += BK_) {
        #pragma unroll
        for (int l = 0; l < 4; l++) {
            int idx = tid + l * 256;
            int ar = idx / BK_, ac = idx % BK_;
            As[ac][ar] = A[(size_t)(row0 + ar) * K + k0 + ac];
            int br = idx / BN, bc = idx % BN;
            Bs[br][bc] = B[(size_t)(k0 + br) * N + col0 + bc];
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < BK_; k++) {
            #pragma unroll
            for (int i = 0; i < TM; i++) ra[i] = As[k][ty + i * 16];
            #pragma unroll
            for (int j = 0; j < TN; j++) rb[j] = Bs[k][tx + j * 16];
            #pragma unroll
            for (int i = 0; i < TM; i++)
                #pragma unroll
                for (int j = 0; j < TN; j++) acc[i][j] += ra[i] * rb[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < TM; i++)
        #pragma unroll
        for (int j = 0; j < TN; j++)
            C[(size_t)(row0 + ty + i * 16) * N + col0 + tx + j * 16] = acc[i][j];
}

// ---------- main ----------
int main(int argc, char** argv) {
    int maxth = argc > 1 ? atoi(argv[1]) : 2;
    FILE* f = fopen("matmul_results.csv", "w");
    fprintf(f, "kind,version,threads,M,K,N,t_ms,gflops,gbs,max_abs,max_rel\n");

    const int CR[8] = {0, 1, 5, 11, 17, 23, 29, 31};   // проверяемые строки (все < 32)

    for (int S : {64, 128, 256, 512, 1024, 2048, 4096, 8192}) {
        int M = S, K = S, N = S;
        size_t nA = (size_t)M * K, nB = (size_t)K * N, nC = (size_t)M * N;
        float *A = alloc_f(nA), *B = alloc_f(nB), *C = alloc_f(nC);
        fill_rand(A, nA, 1, -1.f, 1.f); fill_rand(B, nB, 2, -1.f, 1.f);

        // эталон в double для 8 строк
        std::vector<double> ref(8 * (size_t)N, 0.0);
        #pragma omp parallel for
        for (int r = 0; r < 8; r++)
            for (int k = 0; k < K; k++) {
                double a = A[(size_t)CR[r] * K + k];
                for (int j = 0; j < N; j++) ref[(size_t)r * N + j] += a * B[(size_t)k * N + j];
            }
        auto check = [&](const float* c) {
            Err e;
            for (int r = 0; r < 8; r++)
                for (int j = 0; j < N; j++) upd(e, c[(size_t)CR[r] * N + j], ref[(size_t)r * N + j], 1e-3);
            return e; };

        double flops = 2.0 * M * K * N, bytes = ((double)nA + nB + nC) * 4;

        // число прогревов и замеров для CPU зависит от размера (иначе наивная версия считает часами)
        int warmC = N >= 2048 ? 1 : (N >= 1024 ? 2 : 3);
        int runsC = N >= 2048 ? 3 : (N >= 1024 ? 5 : 10);

        auto run_cpu = [&](const char* kind, const char* name, int th, MmFn fn, bool subset) {
            omp_set_num_threads(th);
            int Meff = (subset && N >= 2048) ? 32 : M;        // приём "32 строки"
            memset(C, 0, nC * sizeof(float));
            double t = bench_cpu_ms([&] { fn(A, B, C, Meff, K, N); }, warmC, runsC);
            t *= (double)M / Meff;
            emit(f, kind, name, th, M, K, N, t, flops, bytes, check(C));
        };

        run_cpu("main", "naive", 1, mm_naive, true);
        for (int th : {1, 2, 4}) run_cpu("main", "omp", th, mm_omp, true);
        run_cpu("main", "omp_simd", maxth, mm_omp_simd, false);

        if (N == 128 || N == 1024 || N == 4096)               // small / medium / large
            for (int th = 1; th <= maxth; th++) {
                run_cpu("scaling", "omp", th, mm_omp, true);
                run_cpu("scaling", "omp_simd", th, mm_omp_simd, false);
            }

        // CUDA
        float *dA, *dB, *dC;
        CUDA_CHECK(cudaMalloc(&dA, nA * 4)); CUDA_CHECK(cudaMalloc(&dB, nB * 4)); CUDA_CHECK(cudaMalloc(&dC, nC * 4));
        CUDA_CHECK(cudaMemcpy(dA, A, nA * 4, cudaMemcpyHostToDevice));
        CUDA_CHECK(cudaMemcpy(dB, B, nB * 4, cudaMemcpyHostToDevice));
        int warm = N >= 4096 ? 2 : 5, runs = N >= 4096 ? 5 : 20;

        auto run_gpu = [&](const char* name, auto launch) {
            CUDA_CHECK(cudaMemset(dC, 0, nC * 4));
            double t = bench_cuda_ms(launch, warm, runs);
            CUDA_CHECK(cudaMemcpy(C, dC, nC * 4, cudaMemcpyDeviceToHost));
            emit(f, "main", name, 0, M, K, N, t, flops, bytes, check(C));
        };
        run_gpu("cuda_naive", [&] {
            dim3 b(16, 16), g((N + 15) / 16, (M + 15) / 16);
            k_naive<<<g, b>>>(dA, dB, dC, M, K, N); });
        run_gpu("cuda_shared", [&] {
            dim3 b(TILE, TILE), g(N / TILE, M / TILE);
            k_shared<<<g, b>>>(dA, dB, dC, M, K, N); });
        run_gpu("cuda_regblock", [&] {
            dim3 b(16, 16), g(N / BN, M / BM);
            k_regblock<<<g, b>>>(dA, dB, dC, M, K, N); });

        cudaFree(dA); cudaFree(dB); cudaFree(dC);
        free(A); free(B); free(C);
    }
    fclose(f);
    return 0;
}
