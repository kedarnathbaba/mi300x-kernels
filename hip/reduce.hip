#include <hip/hip_runtime.h>
#include <iostream>

__global__ void reduce_sum(const float* in, float* out, int n) {
    __shared__ float sdata[256];

    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;

    sdata[tid] = (i < n) ? in[i] : 0.0f;
    __syncthreads();

    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s)
            sdata[tid] += sdata[tid + s];
        __syncthreads();
    }

    if (tid == 0)
        out[blockIdx.x] = sdata[0];
}

int main() {
    int n = 1 << 20;
    int threads = 256;
    int blocks = (n + threads - 1) / threads;

    float *h = new float[n];
    for (int i = 0; i < n; i++) h[i] = 1.0f;

    float *din, *dout;
    hipMalloc(&din, n * sizeof(float));
    hipMalloc(&dout, blocks * sizeof(float));

    hipMemcpy(din, h, n * sizeof(float), hipMemcpyHostToDevice);

    hipLaunchKernelGGL(reduce_sum, dim3(blocks), dim3(threads), 0, 0,
                       din, dout, n);
    hipDeviceSynchronize();

    std::cout << "Launched reduction kernel\n";
}
