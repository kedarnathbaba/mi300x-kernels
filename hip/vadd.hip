#include <hip/hip_runtime.h>
#include <iostream>

__global__ void vadd(const float* a, const float* b, float* c, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) c[i] = a[i] + b[i];
}

int main() {
    int n = 1 << 20;
    size_t bytes = n * sizeof(float);

    float *ha = new float[n], *hb = new float[n];
    for (int i = 0; i < n; i++) { ha[i] = 1.0f; hb[i] = 2.0f; }

    float *da, *db, *dc;
    hipMalloc(&da, bytes);
    hipMalloc(&db, bytes);
    hipMalloc(&dc, bytes);

    hipMemcpy(da, ha, bytes, hipMemcpyHostToDevice);
    hipMemcpy(db, hb, bytes, hipMemcpyHostToDevice);

    dim3 block(256);
    dim3 grid((n + block.x - 1) / block.x);
    hipLaunchKernelGGL(vadd, grid, block, 0, 0, da, db, dc, n);

    hipDeviceSynchronize();
    hipMemcpy(ha, dc, bytes, hipMemcpyDeviceToHost);

    std::cout << "c[0] = " << ha[0] << std::endl;

    hipFree(da); hipFree(db); hipFree(dc);
    delete[] ha; delete[] hb;
}
