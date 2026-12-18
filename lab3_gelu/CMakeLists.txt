
cmake_minimum_required(VERSION 3.16)

set(CMAKE_ASC_ARCHITECTURES "dav-2201" CACHE STRING "NPU architecture")

find_package(ASC REQUIRED)

project(erf_test LANGUAGES ASC)

add_executable(demo erf_test.asc)

target_compile_options(demo PRIVATE
    $<$<COMPILE_LANGUAGE:ASC>:--npu-arch=${CMAKE_ASC_ARCHITECTURES}>
)

# Математическая библиотека для CPU reference (erf, sqrt).
target_link_libraries(demo PRIVATE m)
