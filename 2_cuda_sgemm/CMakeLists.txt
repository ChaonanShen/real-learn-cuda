cmake_minimum_required(VERSION 3.28)
project(gemm LANGUAGES CXX CUDA)


# 所有 reduce 版本的名字（不带后缀）
set(PROGS
    gemm_v0_global_memory
    gemm_v1_shared_memory
    gemm_v2_shared_memory_sliding_window
    gemm_v3_increase_workload_per_thread
)

# 遍历每个版本，生成可执行文件并设置相同编译规则
foreach(PROG IN LISTS PROGS)
    add_executable(${PROG} ${PROG}.cu)
    target_link_libraries(${PROG} PRIVATE ${CUDA_cublas_LIBRARY})
    
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        target_compile_options(${PROG} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-G>)
    endif()
endforeach()
