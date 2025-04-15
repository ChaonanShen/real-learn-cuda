#include <cstdio>
#include <cuda.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// cudaMalloc第一个参数得是二级指针void**，可以理解成引用一个指针（就像malloc返回一个指针一样，cudaMalloc就是用参数返回个float*）

#define THREAD_PER_BLOCK 256

__global__ void reduce(float *d_in, float *d_out) {

}

bool check(float *out1, float *out2, int n) {
    for (int i=0; i<n; i++) {
        if (abs(out1[i] - out2[i]) > 1e-6)
            return false;
    }
    return true;
}


int main() {
    printf("hello reduce\n");

    const int N = 32 * 1024 * 1024;

    float *input = (float *)malloc(N * sizeof(float));
    float *d_input; 
    cudaMalloc((void **)&d_input, N * sizeof(float));

    int block_num = N / THREAD_PER_BLOCK;
    float *d_output; // gpu中存储结果的显存
    cudaMalloc((void **)&d_output, (N / THREAD_PER_BLOCK) * sizeof(float));
    float *cpu_result = (float *)malloc((N / THREAD_PER_BLOCK) * sizeof(float));
    float *gpu_result = (float *)malloc((N / THREAD_PER_BLOCK) * sizeof(float));

    // 初始化input
    for (int i=0; i<N; i++) {
        input[i] = 2.0 * (float)drand48() - 1.0;
    }
    // d_input也一样初始化（直接复制input）
    cudaMemcpy(d_input, input, N * sizeof(float), cudaMemcpyHostToDevice);

    // cpu计算reduce结果到result
    for (int i=0; i<block_num; i++) {
        float cur = 0;
        for (int j=0; j<THREAD_PER_BLOCK; j++) {
            cur += input[i * THREAD_PER_BLOCK + j];
        }
        cpu_result[i] = cur;
    }

    // gpu计算reduce结果到output
    dim3 Grid(N / THREAD_PER_BLOCK, 1);
    dim3 Block(THREAD_PER_BLOCK, 1);
    reduce<<<Grid, Block>>>(d_input, d_output);
    cudaMemcpy(gpu_result, d_output, block_num * sizeof(float), cudaMemcpyDeviceToHost);

    if (check(cpu_result, gpu_result, block_num)) {
        printf("the ans is right\n");
    } else {
        printf("the ans is wrong\n");
        for (int i=0; i<block_num; i++) {
            printf("%lf", cpu_result[i]);
        }
        printf("\n");
    }

    cudaFree(d_input);
    cudaFree(d_output);
    free(input);
    free(cpu_result);
    free(gpu_result);

    return 0;
}