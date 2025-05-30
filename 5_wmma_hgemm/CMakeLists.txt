cmake_minimum_required(VERSION 3.28)
project(hgemm_wmma LANGUAGES CXX CUDA)

set(CMAKE_CUDA_ARCHITECTURES 70)

set(PROGS
    wmma_v0_m16n16k16_naive
)

# 遍历每个版本，生成可执行文件并设置相同编译规则
foreach(PROG IN LISTS PROGS)
    add_executable(${PROG} ${PROG}.cu)
    target_link_libraries(${PROG} PRIVATE ${CUDA_cublas_LIBRARY})
    
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        target_compile_options(${PROG} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-G>)
    endif()
endforeach()
