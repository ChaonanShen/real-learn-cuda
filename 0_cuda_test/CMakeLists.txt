
cmake_minimum_required(VERSION 3.28)
project(test LANGUAGES CXX CUDA)

# find_package(BLAS REQUIRED)
add_executable(cuda_test cuda_test.cu)
# target_link_libraries(cuda_test PRIVATE CUDA::cudart ${CUDA_cublas_LIBRARY} ${BLAS_LIBRARAIES}) 
target_link_libraries(cuda_test PRIVATE ${CUDA_cublas_LIBRARY}) 


if(CMAKE_BUILD_TYPE STREQUAL "Debug")
    target_compile_options(cuda_test PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-G>)
endif()
