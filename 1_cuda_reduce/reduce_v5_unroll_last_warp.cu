#include <cstdio>
#include <cuda.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// 每个block处理THREAD_PER_BLOCK长的子数组
#define THREAD_PER_BLOCK 256 

__device__ void warpReduce(volatile float *cache, unsigned int tid) {
    cache[tid] += cache[tid + 32];
    cache[tid] += cache[tid + 16];
    cache[tid] += cache[tid + 8];
    cache[tid] += cache[tid + 4];
    cache[tid] += cache[tid + 2];
    cache[tid] += cache[tid + 1];
}

__global__ void reduce(float *d_input, float *d_output) {
    unsigned int tid = threadIdx.x;  
    //这情况下THREAD_PER_BLOCK就是blockDim.x，也即会使用到线程数目
    __shared__ float sdata[THREAD_PER_BLOCK]; // block内线程共享的内存

    float *block_begin = d_input + blockDim.x * blockIdx.x * 2; // block需要处理的那段数据的开头
    sdata[tid] = block_begin[tid] + block_begin[tid + THREAD_PER_BLOCK];
    __syncthreads();


    for (unsigned int s=blockDim.x/2; s>32; s>>=1) { 
        if (tid < s) {
            sdata[tid] += sdata[tid + s];
        }
        __syncthreads();
    }

    if (tid < 32) {
        warpReduce(sdata, tid);
    }

    if (tid == 0) {
        d_output[blockIdx.x] = sdata[0];
    }
}

bool float_equal(float n1, float n2) {
    return abs(n1 - n2) < 0.005;
}

bool check(float *out1, float *out2, int n) {
    for (int i=0; i<n; i++) {
        if (!float_equal(out1[i], out2[i])) {
            printf("%d %lf %lf\n", i, out1[i], out2[i]);
            return false;
        }
    }
    return true;
}

int main() {
    // 数组总长度
    const int N = 1024 * 1024; // 似乎GPU被用的很多的时候，不能设置太大？
    const int block_num = N / THREAD_PER_BLOCK / 2;
    float *input = (float *)malloc(N * sizeof(float));

    float *d_input; 
    cudaMalloc((void **)&d_input, N * sizeof(float));

    float *d_output; // gpu中存储结果的显存
    cudaMalloc((void **)&d_output, THREAD_PER_BLOCK * sizeof(float));
    float *cpu_result = (float *)malloc(THREAD_PER_BLOCK * sizeof(float));
    float *gpu_result = (float *)malloc(THREAD_PER_BLOCK * sizeof(float));

    // 初始化input
    // 之前弄成input[i]=i，但是这样累加数值会过大，跟深度学习应用实际不符
    for (int i=0; i<N; i++) {
        input[i] = 2.0 * (float)drand48() - 1.0;
    }
    
    // d_input也一样初始化（直接复制input）
    cudaMemcpy(d_input, input, N * sizeof(float), cudaMemcpyHostToDevice);

    // cpu计算reduce结果到result
    for (int i=0; i<block_num; i++) {
        float cur = 0;
        for (int j=0; j<THREAD_PER_BLOCK*2; j++) { // cpu里也是分段计算，以验证gpu计算结果正确性
            cur += input[i * THREAD_PER_BLOCK * 2 + j];
        }
        cpu_result[i] = cur;
    }

    // gpu计算reduce结果到output
    dim3 Grid(block_num, 1);
    dim3 Block(THREAD_PER_BLOCK, 1);
    reduce<<<Grid, Block>>>(d_input, d_output);
    
    cudaMemcpy(gpu_result, d_output, THREAD_PER_BLOCK * sizeof(float), cudaMemcpyDeviceToHost);

    if (check(cpu_result, gpu_result, THREAD_PER_BLOCK)) {
        printf("the ans is right\n");
    } else {
        printf("the ans is wrong\n");
    }

    cudaFree(d_input);
    cudaFree(d_output);
    free(input);
    free(cpu_result);
    free(gpu_result);

    return 0;
}
