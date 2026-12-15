#include <cublas_v2.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <initializer_list>

#define CUDA(call) do { auto status = (call); if (status != cudaSuccess) { \
    std::fprintf(stderr, "%s: %s\n", #call, cudaGetErrorString(status)); std::exit(1); } } while (0)
#define BLAS(call) do { auto status = (call); if (status != CUBLAS_STATUS_SUCCESS) { \
    std::fprintf(stderr, "%s: cuBLAS status %d\n", #call, status); std::exit(1); } } while (0)

__global__ void init(__nv_bfloat16* p, size_t n, unsigned salt) {
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
        unsigned v = static_cast<unsigned>(i) * 747796405u + salt;
        v = ((v >> ((v >> 28) + 4)) ^ v) * 277803737u;
        p[i] = __float2bfloat16((static_cast<float>((v >> 16) & 65535u) - 32768.0f) / 32768.0f);
    }
}

int main() {
    cublasHandle_t handle;
    BLAS(cublasCreate(&handle));
    BLAS(cublasSetMathMode(handle, CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION));
    cudaEvent_t start, stop;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));
    std::puts("n,trial,ms_per_gemm,tflop_s,check");
    for (int n : {8192, 16384, 24576}) {
        const size_t count = static_cast<size_t>(n) * n;
        __nv_bfloat16 *a, *b;
        float* c;
        CUDA(cudaMalloc(&a, count * sizeof(*a)));
        CUDA(cudaMalloc(&b, count * sizeof(*b)));
        CUDA(cudaMalloc(&c, count * sizeof(*c)));
        init<<<4096, 256>>>(a, count, 1);
        init<<<4096, 256>>>(b, count, 2981447073u);
        CUDA(cudaGetLastError());
        const float alpha = 1, beta = 0;
        auto gemm = [&] {
            BLAS(cublasGemmEx(handle, CUBLAS_OP_N, CUBLAS_OP_N, n, n, n,
                &alpha, a, CUDA_R_16BF, n, b, CUDA_R_16BF, n,
                &beta, c, CUDA_R_32F, n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
        };
        for (int i = 0; i < 20; ++i) gemm();
        for (int trial = 0; trial < 5; ++trial) {
            constexpr int repeats = 50;
            CUDA(cudaEventRecord(start));
            for (int i = 0; i < repeats; ++i) gemm();
            CUDA(cudaEventRecord(stop));
            CUDA(cudaEventSynchronize(stop));
            float ms, sample;
            CUDA(cudaEventElapsedTime(&ms, start, stop));
            CUDA(cudaMemcpy(&sample, c, sizeof(sample), cudaMemcpyDeviceToHost));
            const double ms_per_gemm = ms / repeats;
            std::printf("%d,%d,%.6f,%.3f,%.8f\n", n, trial + 1, ms_per_gemm,
                2.0 * n * n * n / (ms_per_gemm * 1e9), sample);
        }
        CUDA(cudaFree(a));
        CUDA(cudaFree(b));
        CUDA(cudaFree(c));
    }
    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));
    BLAS(cublasDestroy(handle));
}
