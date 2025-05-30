mma - matrix multiply-accumulate\
wmma - warp matrix multiply-accumulate

## v0 m16n16k16 naive 
其实就是之前GEMM的block tile + k tile，只不过用上了wmma的接口

common的接口来自:https://github.com/Bruce-Lee-LY/cuda_hgemm

编译时出现一些问题，似乎是要指定Volta架构，在cmake中加上 set(CMAKE_CUDA_ARCHITECTURES 70) 即可解决\
在命令行中则使用nvcc -arch=sm_70 -o test v0_m16n16k16_naive.cu -lcublas\
其中-arch=sm_70就是指定Volta架构