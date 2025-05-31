#include <cstdio>

inline __device__ __host__ size_t div_ceil(size_t a, size_t b) {
    return (a + b - 1) / b;
}

#define A(i, j) a[(i) * n + (j)]
#define B(i, j) b[(i) * n + (j)]

void random_matrix(int m, int n, float *a) {
    for (int i = 0; i < m; i++)
        for (int j = 0; j < n; j++)
#if 1
            A(i, j) = 2.0 * (float)drand48() - 1.0;
#else
            A(i, j) = (j - i) % 3;
#endif
}

float compare_matrices(int m, int n, float *a, float *b) {
    int i, j;
    float max_diff = 0.0, diff;
    int printed = 0;

    for (i = 0; i < m; i++) {
        for (j = 0; j < n; j++) {
            diff = abs(A(i, j) - B(i, j));
            max_diff = (diff > max_diff ? diff : max_diff);
            if (0 == printed)
                if (max_diff > 0.005f || max_diff < -0.005f) {
                    printf("\n error: i %d  j %d diff %f  got %f  expect %f ", i, j, max_diff, A(i, j), B(i, j));
                    printed = 1;
                }
        }
    }
    return max_diff;
}

// 有了这个宏之后计算思路清晰很多
#define OFFSET(row, col, ld) ((row) * (ld) + (col))

void cpu_sgemm(float *A_ptr, float *B_ptr, float *C_ptr, const int M, const int N, const int K) {
    for (int m = 0; m < M; m++) {
        for (int n = 0; n < N; n++) {
            float temp = 0.f;
            for (int k = 0; k < K; k++) {
                temp += A_ptr[OFFSET(m, k, K)] * B_ptr[OFFSET(k, n, N)];
            }
            C_ptr[OFFSET(m, n, N)] = temp;
        }
    }
}

// 每个thread block计算结果矩阵中BM*BN的小块 - block tiling
template <const int BM, const int BN, const int K_>
__global__ void cuda_sgemm(float *A_ptr, float *B_ptr, float *C_ptr, const int M, const int N, const int K) {
    __shared__ float sa[BM][K_], sb[K_][BN]; // K不能通过参数传入，只能通过模板参数传入 其实K=K_

    // const int bx = blockIdx.x, by = blockIdx.y;
    const int tx = threadIdx.x, ty = threadIdx.y;

    // 当前(m, n)号线程就计算C(m, n)的值
    const int m = threadIdx.x + blockDim.x * blockIdx.x;
    const int n = threadIdx.y + blockDim.y * blockIdx.y;

    // 读入数据 - 数据有重复搬运，但是没关系，其他线程闲着也是闲着（希望别有啥读冲突吧）
    for (int k=0; k<K; k++) {
        sa[tx][k] = A_ptr[OFFSET(m, k, K)];
        sb[k][ty] = B_ptr[OFFSET(k, n, N)];
    }
    __syncthreads();

    if (m < M && n < N) {
        float sum = 0.f;
        for (int k = 0; k < K; k++) {
            sum += sa[tx][k] * sb[k][ty];
        }
        C_ptr[OFFSET(m, n, N)] = sum;
    }
}

int main() {
    // 使用太多shared memory会报错！这里只能调小矩阵
    const int m = 512;
    const int n = 1024;
    const int k = 768;
    const size_t mem_size_A = m * k * sizeof(float);
    const size_t mem_size_B = k * n * sizeof(float);
    const size_t mem_size_C = m * n * sizeof(float);

    float *matrix_A_host = (float *)malloc(mem_size_A);
    float *matrix_B_host = (float *)malloc(mem_size_B);

    float *matrix_C_host_gpu_calc = (float *)malloc(mem_size_C);
    float *matrix_C_host_cpu_calc = (float *)malloc(mem_size_C);

    random_matrix(m, k, matrix_A_host);
    random_matrix(k, n, matrix_B_host);
    memset(matrix_C_host_gpu_calc, 0, mem_size_C);
    memset(matrix_C_host_cpu_calc, 0, mem_size_C);

    float *matrix_A_device, *matrix_B_device, *matrix_C_device;
    cudaMalloc((void **)&matrix_A_device, mem_size_A);
    cudaMalloc((void **)&matrix_B_device, mem_size_B);
    cudaMalloc((void **)&matrix_C_device, mem_size_C);

    cudaMemcpy(matrix_A_device, matrix_A_host, mem_size_A, cudaMemcpyHostToDevice);
    cudaMemcpy(matrix_B_device, matrix_B_host, mem_size_B, cudaMemcpyHostToDevice);

    cpu_sgemm(matrix_A_host, matrix_B_host, matrix_C_host_cpu_calc, m, n, k);

    constexpr int BM = 8, BN = 8;
    dim3 block(BM, BN);
    dim3 grid(div_ceil(m, BM), div_ceil(n, BN));
    cuda_sgemm<BM, BN, k><<<grid, block>>>(matrix_A_device, matrix_B_device, matrix_C_device, m, n, k);

    cudaMemcpy(matrix_C_host_gpu_calc, matrix_C_device, mem_size_C, cudaMemcpyDeviceToHost);

    float diff = compare_matrices(m, n, matrix_C_host_gpu_calc, matrix_C_host_cpu_calc);
    if (diff > 0.5f || diff < -0.5f) {
        printf("diff too big !\n");
        exit(-1);
    } else {
        printf("right\n");
    }

    free(matrix_A_host);
    free(matrix_B_host);
    free(matrix_C_host_cpu_calc);
    free(matrix_C_host_gpu_calc);

    cudaFree(matrix_A_device);
    cudaFree(matrix_B_device);
    cudaFree(matrix_C_device);

    return 0;
}