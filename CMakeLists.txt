cmake_minimum_required(VERSION 3.16.3)
project(real_learn_cuda VERSION 0.1.0 LANGUAGES CUDA CXX C)

find_package(CUDAToolkit)

add_subdirectory(0_cuda_test)
add_subdirectory(1_cuda_reduce)