Reduce算法，就是计算x = x0 @ x1 @ x2 ... @ xn 其中@是某种binary运算

GPU架构是Grid里有多个线程块Block，Block里有多个线程Thread执行计算（注意这些名字是因为历史原因所以很奇怪）

我们的问题是，长为N的数组，用block_num个Block去处理，每个Block有thread_per_block个线程去处理thread_per_block长的子数组（特别注意，这里*分给每个线程块thread_per_block个元素，也需要线程块拿出thread_per_block个线程来处理*），也即 N = block_num * thread_per_block

每个block就是要利用thread_per_block个线程将thread_per_block长的子数组归约成一个数字，并且尽量快

代码里reduce函数就是处理某个block的thread_per_block，代码里是指定了N以及thread_per_block，自动得出需要多少个block来处理

## v0 global memory版本
cuda是只需要写每个block内的算法就行（每个block内所有threads都会执行这份代码，用threadIdx区分不同threads）

```cpp
for (unsigned int i=1; i<blockDim.x; i*=2) { // 想象i从1->2->4->...
    if (tid % (i*2) == 0) {
        s[tid] += s[tid + i];
    }
    __syncthreads();
}
```

最核心的这段代码，配合上下图就能理解清楚了（看着复杂，其实很简单，每轮相加的两个数间隔翻倍）

```
tid        0          2          4          6          8    
第一轮 s[0]+=s[1] s[2]+=s[3] s[4]+=s[5] s[6]+=s[7] s[8]+=s[9] ...
第二轮 s[0]+=s[2]            s[4]+=s[6]            s[8]+=s[10] ...
第三轮 s[0]+=s[4]                                  s[8]+=s[12] ...
...
```

![alt text](../images/reduce_v0.png)

## v1 shared memory版本

算法跟最初只用global memory版本差不多，只不过把每个block各自需要的数据搬运到shared memory上，block中每个thread搬运一个

## v2 同一个warp中尽量减少分支运算

GPU的原理中，block内32个线程形成一个线程束warp，同一个warp中所有线程必定执行相同指令

对于分支运算，warp是先让满足条件A的线程先执行（其余暂停），再让满足条件B的线程执行（其余暂停），... => 可见分支运算对性能影响很大

注意分布，0~31 32~63 64~93 ... 分别是一组warp

注意数据加的方法依然是之前那样

但是执行操作的线程不一样了！

之前是（假设block中16个线程）
```
第一轮 0 2 4 6 8 10 12 14 线程做
第二轮 0   4   8    12    线程做
第三轮 0       8          线程做
...
```

这里改成
```
第一轮 0 1 2 3 4 5 6 7  线程做
第二轮 0 1 2 3          线程做
第三轮 0 1              线程做
...
```

假设每个block有256个线程，也即8个warp

第一次迭代时前4个warp和后4个warp各自做同样指令\
第二次迭代时前2个warp和后6个warp各自做同样指令\
第三次迭代时第1个warp和后7个warp各自做同样指令

这样虽然看着仍有分支语句，但能保证尽可能多的warp是做同样指令

妙哉妙哉！

这次继续学习，对GPU很多硬件机制理解更深了，于是学起来更顺利了

## v3 尽量减少bank冲突

似乎是不同线程访问同一个bank中的地址会有冲突

![alt text](../images/reduce_v3.png)

注意，绿色下面红橙条里，红色表示进行加法的线程

（其实还是没有那么理解bank conflict）

## v4 

## v5 unroll last warp
做线程同步__syncthreads()有开销，在reduce最终只剩下第一个warp进行运算时，就不需要同步了

要注意一个坑点，其实时可以这么写的
```cpp
if (tid < 32) {
    sdata[tid] += sdata[tid + 32];
    sdata[tid] += sdata[tid + 16];
    sdata[tid] += sdata[tid + 8];
    sdata[tid] += sdata[tid + 4];
    sdata[tid] += sdata[tid + 2];
    sdata[tid] += sdata[tid + 1];
}
```
但是这样写如果sdata数组不加上volatile，就会被编译优化，变为
```cpp
if (tid < 32) {
    sdata[tid] += sdata[tid + 32] + sdata[tid + 16] 
                + sdata[tid + 8] + sdata[tid + 4] 
                + sdata[tid + 2] + sdata[tid + 1];
}
```
这就会影响结果了，因为原本每次执行一行加法后sdata都被变化

避免编译优化的一个办法是直接sdata数组*加上volatile*，但是其实我只需要这段代码中避免被编译优化，所以可以抽象出一个函数，传入的sdata数组是volatile的即可

加上volatile后，编译器会严格限制对该变量的优化，进制访问合并或省略，进制对该变量访问做重新排序

```cpp
__device__ void warpReduce(volatile float *cache, unsigned int tid) {
    cache[tid] += cache[tid + 32];
    cache[tid] += cache[tid + 16];
    cache[tid] += cache[tid + 8];
    cache[tid] += cache[tid + 4];
    cache[tid] += cache[tid + 2];
    cache[tid] += cache[tid + 1];
}
```