#include <cstdio>
#include <cuda.h>
#include <stdlib.h>
#include <cuda_runtime.h>

// 每个block处理THREAD_PER_BLOCK长的子数组
#define THREAD_PER_BLOCK 256 

__global__ void reduce(float *d_input, float *d_output) {
    // printf("blockIdx.x=%d threadIdx.x=%d\n", blockIdx.x, threadIdx.x);
    // blockDim.x就是THREAD_PER_BLOCK, gridDim.x就是BLOCK_NUM（但是代码里）
    unsigned int tid = threadIdx.x; 
    // tid就是0~THREAD_PER_BLOCK-1(每个block内部线程编号)，遍历tid就遍历了整个该block需要处理的子数组
    
    __shared__ float shared[THREAD_PER_BLOCK]; // block内线程共享的内存

    float *block_begin = d_input + blockDim.x * blockIdx.x; // block需要处理的那段数据的开头
    // 每个线程搬运一个数据到shared memory
    shared[tid] = block_begin[tid];
    __syncthreads();

    float *s = shared;

    /*
        这段不要直接想抽象的，从具体的入手 - 就是不断两两相加
        第一轮i=1  s[0]+=s[1] s[2]+=s[3] s[4]+=s[5] ...
        第二轮i=2  s[0]+=s[2] s[4]+=s[6] ...  
        ...
    */
    for (unsigned int i=1; i<blockDim.x; i*=2) { // 想象i从1->2->4->...
        if (tid % (i*2) == 0) {
            s[tid] += s[tid + i];
        }
        __syncthreads();
    }
    if (tid == 0) {
        d_output[blockIdx.x] = s[0];
    }
}

bool check(float *out1, float *out2, int n) {
    for (int i=0; i<n; i++) {
        if (abs(out1[i] - out2[i]) > 1e-6)
            return false;
    }
    return true;
}


int main() {
    // 数组总长度
    const int N = 256 * 256; // 似乎GPU被用的很多的时候，不能设置太大？
    const int block_num = N / THREAD_PER_BLOCK;
    float *input = (float *)malloc(N * sizeof(float));

    float *d_input; 
    cudaMalloc((void **)&d_input, N * sizeof(float));

    float *d_output; // gpu中存储结果的显存
    cudaMalloc((void **)&d_output, THREAD_PER_BLOCK * sizeof(float));
    float *cpu_result = (float *)malloc(THREAD_PER_BLOCK * sizeof(float));
    float *gpu_result = (float *)malloc(THREAD_PER_BLOCK * sizeof(float));

    // 初始化input
    for (int i=0; i<N; i++) {
        input[i] = (float)i;
    }
    
    // d_input也一样初始化（直接复制input）
    cudaMemcpy(d_input, input, N * sizeof(float), cudaMemcpyHostToDevice);

    // cpu计算reduce结果到result
    for (int i=0; i<block_num; i++) {
        float cur = 0;
        for (int j=0; j<THREAD_PER_BLOCK; j++) { // cpu里也是分段计算，以验证gpu计算结果正确性
            cur += input[i * THREAD_PER_BLOCK + j];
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
        for (int i=0; i<THREAD_PER_BLOCK; i++) { // 不对就打印出正确的归约结果
            printf("%lf %lf\n", cpu_result[i], gpu_result[i]);
        }
    }

    cudaFree(d_input);
    cudaFree(d_output);
    free(input);
    free(cpu_result);
    free(gpu_result);

    return 0;
}