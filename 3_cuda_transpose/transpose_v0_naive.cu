#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>

#define OFFSET(row, col, ld) ((row) * (ld) + (col))

void cpu_transpose(float *in, float *out, const int M, const int N) {
    for (int i=0; i<M; i++) {
        for (int j=0; j<N; j++) {
            out[OFFSET(j, i, M)] = in[OFFSET(i, j, N)];
        }
    }
}

__global__ void gpu_transpose(float *in, float *out, const int M, const int N) {
    // x方向是N方向，y方向是M方向  in[row, col] -> out[col, row]
    int col = threadIdx.x + blockDim.x * blockIdx.x;
    int row = threadIdx.y + blockDim.y * blockIdx.y;
    out[OFFSET(col, row, M)] = in[OFFSET(row, col, N)];
}

bool check(float *cpu_result, float *gpu_result, const int size) {
    for (int i=0; i<size; i++) {
        if (cpu_result[i] != gpu_result[i]) // 注意，只是转置结果应该完全一样，不会有误差
            return false;
    }
    return true;
}

// void print_mat(const char *name, float *m, const int row, const int col) {
//     printf("%s:\n", name);
//     for (int i=0; i<row; i++) {
//         for (int j=0; j<col; j++) {
//             printf("%4.2f ", m[OFFSET(i, j, col)]);
//         }
//         printf("\n");
//     }
// }

int main() {
    const int M = 1024, N = 512;
    const int MAT_SIZE = M * N;
    const int BM = 16, BN = 16; // 分块

    float *input_host = (float *)calloc(MAT_SIZE, sizeof(float)); // 原始的M*N矩阵
    float *output_host_cpu = (float *)calloc(MAT_SIZE, sizeof(float)); // 通过cpu计算出来的结果
    float *output_host_gpu = (float *)calloc(MAT_SIZE, sizeof(float)); // 通过gpu计算出来的结果


    for (int i = 0; i < MAT_SIZE; i++) {
        input_host[i] = 2.0 * (float)drand48() - 1.0;
    }

    // print_mat("input_host", input_host, M, N);
    // print_mat("output_host_cpu", output_host_cpu, N, M);
    // print_mat("output_host_gpu", output_host_gpu, N, M);

    cpu_transpose(input_host, output_host_cpu, M, N);

    float *input_device, *output_device; // GPU上的显存
    cudaMalloc(&input_device, sizeof(float) * MAT_SIZE);
    cudaMalloc(&output_device, sizeof(float) * MAT_SIZE);

    cudaMemcpy(input_device, input_host, sizeof(float) * MAT_SIZE, cudaMemcpyHostToDevice);
    dim3 block(BN, BM), grid((N+BN-1)/BN, (M+BM-1)/BM);
    gpu_transpose<<<grid, block>>>(input_device, output_device, M, N);
    cudaMemcpy(output_host_gpu, output_device, sizeof(float) * MAT_SIZE, cudaMemcpyDeviceToHost);

    // print_mat("output_host_cpu", output_host_cpu, N, M);
    // print_mat("output_host_gpu", output_host_gpu, N, M);    

    if (check(output_host_cpu, output_host_gpu, MAT_SIZE)) {
        printf("right\n");
    } else {
        printf("wrong\n");
    }

}