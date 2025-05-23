# GEMM算法  

M\*K矩阵A和K\*N矩阵B的matmul结果C

## v0 global memory

参考 \
https://zhuanlan.zhihu.com/p/657632577\
https://github.com/xlite-dev/LeetCUDA/blob/main/kernels/sgemm/sgemm.cu

每个thread block计算C矩阵的一个BLOCK\*BLOCK小块\
于是总共需要⌈M/BLOCK⌉ * ⌈N/BLOCK⌉个thread block\
每个thread block中安排BLOCK\*BLOCK个线程各自计算一个行列积\
这么理解：计算C[x, y]的线程，将A的x这行和B的y这列读入（同步一次后block内所有线程就读入了两条子矩阵）；然后计算C[x, y]

## v1 shared memory
将计算某个结果矩阵小块的BLOCK\*K和K\*BLOCK的两条直接放入shared memory\
这叫Block Tiling，每个thread block计算个BM\*BN的小块（这里简单化BM=BN=BLOCK）

![alt text](../images/gemm_v1.png)

但问题是对于大矩阵，这样的两条子矩阵可能shared memory放不下，解决方法是两条子矩阵也切成一个个小方块（这样控制两个小方块能放入shared memory即可）

## v2 shared memory sliding window
按照LeetCuda说法，似乎是叫block tiling + k tiling\
其实整体代码差不多，除了多了一个对k的循环\
依然是每个block中的thread读入一个行列（只不过分成k份读），依然是每个thread计算一个行列积（只不过分成k段计算）

额外：特意在kernel传入grid参数时n在前m在后，这样blockDim.x threadIdx.x指的是n方向\
注意threadIdx.x 0~31是一个warp，linear_tid = threadIdx.x + threadIdx.y * blockDim.x\
这样子读写似乎就满足memory coalescing (TODO: 之后要搞个实验对比下！)\
tiling最好就是个正方形B\*B，这样一个B\*B个线程就能读取\
或者sa sb都是同样形状的长方形B\*K，这样B\*K个线程就能读取\
总归是让block中线程数量大于tile方块大小，这样每个线程往sa sb各自搬运一个数据即可
