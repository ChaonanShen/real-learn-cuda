# GEMM算法  

M\*K矩阵A和K\*N矩阵B的matmul结果C

## v0 global memory

参考 \
https://zhuanlan.zhihu.com/p/657632577\
https://github.com/xlite-dev/LeetCUDA/blob/main/kernels/sgemm/sgemm.cu

每个thread block计算C矩阵的一个BLOCK\*BLOCK小块\
于是总共需要⌈M/BLOCK⌉ * ⌈N/BLOCK⌉个thread block\
每个thread block中安排BLOCK\*BLOCK个线程各自计算一个行列积

## v1 shared memory
将计算某个结果矩阵小块的BLOCK\*K和K\*BLOCK的两条直接放入shared memory\
![alt text](../images/gemm_v1.png)


