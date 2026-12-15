#include <cuda_runtime.h>

#include <cstdio>

__global__ void hello_cuda() {
    // blockIdx.x identifies this block; threadIdx.x identifies this thread in the block.
    printf("Hello from block %d, thread %d\n", blockIdx.x, threadIdx.x);
}

int main() {
    // Launch two blocks containing four CUDA threads each.
    hello_cuda<<<2, 4>>>();

    // Check errors reported immediately by the kernel launch.
    cudaError_t error = cudaGetLastError();
    if (error != cudaSuccess) {
        std::fprintf(stderr, "Kernel launch failed: %s\n", cudaGetErrorString(error));
        return 1;
    }

    // Kernel launches are asynchronous; synchronization waits for device work to finish.
    error = cudaDeviceSynchronize();
    if (error != cudaSuccess) {
        std::fprintf(stderr, "Kernel execution failed: %s\n", cudaGetErrorString(error));
        return 1;
    }

    // GPU threads execute concurrently, so printf output ordering is not guaranteed.
    return 0;
}
