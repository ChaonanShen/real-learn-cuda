Reduce算法，就是计算x = x0 @ x1 @ x2 ... @ xn 其中@是某种binary运算

GPU架构是Grid里有多个线程块Block，Block里有多个线程Thread执行计算（注意这些名字是因为历史原因所以很奇怪）

我们的问题是，长为N的数组，用block_num个Block去处理，每个Block有thread_per_block个线程去处理thread_per_block长的子数组（特别注意，这里*分给每个线程块thread_per_block个元素，也需要线程块拿出thread_per_block个线程来处理*），也即 N = block_num * thread_per_block

每个block就是要利用thread_per_block个线程将thread_per_block长的子数组归约成一个数字，并且尽量快

代码里reduce函数就是处理某个block的thread_per_block，代码里是指定了N以及thread_per_block，自动得出需要多少个block来处理

### v1 shared memory版本

算法跟最初只用global memory版本差不多，只不过把每个block各自需要的数据搬运到shared memory上，block中每个thread搬运一个