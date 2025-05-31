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

// 每个block处理STEP*STEP方块，STEP=BLOCK*STRIDE，每个block有BLOCK*BLOCK线程，每个线程计算出STRIDE*STRIDE个结果
template <const int BLOCK, const int STRIDE>
__global__ void cuda_sgemm(float *A_ptr, float *B_ptr, float *C_ptr, const int M, const int N, const int K) {
    // 目前用的V100 shared memory是48KB
    // 理论使用值是BLOCK*BLOCK*2*4/1024KB => B<=78 
    const int STEP = BLOCK * STRIDE;
    __shared__ float sa[STEP][STEP], sb[STEP][STEP]; 
    float temp[STRIDE][STRIDE] = {0}; // thread local memory, registers?

    // 特别注意N方向是threadIdx.x blockDim.x
    const int tx = threadIdx.x, ty = threadIdx.y;
    const int bx = blockIdx.x, by = blockIdx.y;

    
    for (int bk=0; bk<div_ceil(K, BLOCK); bk++) {
        // 读入shared memory
        for (int i=0; i<STRIDE; i++) {
            for (int j=0; j<STRIDE; j++) {
                // 这里理清楚这些下标，可以按照跨过几个STEP=>跨过几个BLOCK=>tx/ty这三个层次想，这样就清晰很多
                // bx/by是标记跨过多少STEP，i/j是标记STEP*STEP方块内跨过多少个BLOCK，tx/ty就是最后BLOCK*BLOCK方块内位置（搞清楚这几个层次，就很清楚了）
                sa[ty+i*BLOCK][tx+j*BLOCK] = A_ptr[OFFSET(by*STEP+i*BLOCK+ty, bk*STEP+j*BLOCK+tx, K)];
                sb[ty+i*BLOCK][tx+j*BLOCK] = B_ptr[OFFSET(bk*STEP+i*BLOCK+ty, bx*STEP+j*BLOCK+tx, N)];
            }
        }
        __syncthreads();

        // 计算  (txy, tx)号线程计算STRIDE*STRIDE区域
        for (int i=0; i<STRIDE; i++) {
            for (int j=0; j<STRIDE; j++) {
                for (int k=0; k<STEP; k++) {
                    temp[i][j] += sa[ty+i*BLOCK][k] * sb[k][tx+j*BLOCK];
                }
            }
        }
        __syncthreads();
    }

    for (int i=0; i<STRIDE; i++) {
        for (int j=0; j<STRIDE; j++) {
            C_ptr[OFFSET(by*STEP+i*BLOCK+ty, bx*STEP+j*BLOCK+tx, N)] = temp[i][j];
        }
    }
}

int main() {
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

    constexpr int BLOCK = 32; // TODO: 诡异的事情，B到64居然计算就会有问题？？
    constexpr int STRIDE = 2;
    dim3 block(BLOCK, BLOCK);
    // 特意n在前，m在后，这样blockDim.x threadIdx.x指的是n方向，这样读取似乎会有memory coalescing
    dim3 grid(div_ceil(div_ceil(n, BLOCK), STRIDE), div_ceil(div_ceil(m, BLOCK), STRIDE));
    cuda_sgemm<BLOCK, STRIDE><<<grid, block>>>(matrix_A_device, matrix_B_device, matrix_C_device, m, n, k);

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