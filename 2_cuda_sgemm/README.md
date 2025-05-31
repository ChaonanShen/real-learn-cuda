# GEMM算法  

M\*K矩阵A和K\*N矩阵B的matmul结果C

## v0 global memory

参考 \
https://zhuanlan.zhihu.com/p/657632577\
https://github.com/xlite-dev/LeetCUDA/blob/main/kernels/sgemm/sgemm.cu\
https://georgelyu.github.io/p/cuda_gemm_opt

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

（光是这么理解个block tiling + k tiling就让我想了一上午，还好最终想通了很多）

## v3 让一个线程做更多的事情
这点比较有趣，之前是BLOCK\*BLOCK大小的两个小矩阵（存入shared memory中），用BLOCK\*BLOCK个线程来计算，相当于一个线程计算一个数据（一个行列积）\
有趣的是如果让更少的线程来计算，一个线程计算T\*T的方块，效率会更高\
似乎是提高寄存器利用率、减少线程间通信开销、提高了算术强度

这个优化得跟v4一起看，如果不这样，就做不到v4那样直接用float4减少访存次数

一些感受：一开始找下标的时候混乱的要死，后来理清楚从 跨过多少STEP=>跨过多少BLOCK=>tx/ty 三层关系后，各个下标就理顺了

## v4 使用float4
底层硬件支持直接搬运4个数据，减少访存次数\
在v2版本中，每个block里一个(tx, ty)线程搬运一个数据\
要想用到float4每次搬运4个float，那就让每个线程多做些事情，这样每个线程能多搬运一些东西（到这里才理解为啥要搞个v3让每个线程多搬运些数据）

## v5 这个版本是分水岭，前面几个都还容易懂
下面说的register其实是指thread local memory，就是每个thread各自很小那一部分内存（直接不加__shared__定义的变量，每个thread独有）

思路1 \
内存层级 global memory -> shared memory -> registers \
从global->shared这层里，用block-tile + k-tile优化减少了global memory读取次数 \
同样道理，从shared->registers这层也可使用类似方法减少shared memory读取次数

思路2 \
从M-N-K循环 => K-M-N循环
![alt text](../images/sgemm_v5.png)
同样是A_tile[m][k] * B_tile[k][n]，后者最内层循环里整个A_tile[m][k]一直都不变；而前者A_tile和B_tile都在变 \
从数学上来看，是从内积变为外积（但我感觉“外积”的理解不直观，不如直接看这个伪代码感知容易）\
（但是问题是前者是每次写入到C_tile的位置都一样，后者每次写入位置都不同，所以写入速度应该有影响，就看到底哪个影响大了）

从这两个思路来理解对shared_memory中计算的改进
