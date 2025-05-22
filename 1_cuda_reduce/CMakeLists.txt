cmake_minimum_required(VERSION 3.28)
project(reduce LANGUAGES CXX CUDA)


# 所有 reduce 版本的名字（不带后缀）
set(REDUCE_VERSIONS
    reduce_v0_global_memory
    reduce_v1_shared_memory
    reduce_v2_no_divergence_branch
    reduce_v3_no_bank_conflict
    reduce_v4_add_while_load
    reduce_v5_unroll_last_warp
    # 继续添加更多版本...
)

# 遍历每个版本，生成可执行文件并设置相同编译规则
foreach(NAME IN LISTS REDUCE_VERSIONS)
    add_executable(${NAME} ${NAME}.cu)
    target_link_libraries(${NAME} PRIVATE ${CUDA_cublas_LIBRARY})
    
    if(CMAKE_BUILD_TYPE STREQUAL "Debug")
        target_compile_options(${NAME} PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-G>)
    endif()
endforeach()
