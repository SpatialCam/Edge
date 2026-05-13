cmake_minimum_required(VERSION 3.18)

# ===== 빌드 옵션 =====
option(USE_CUDA "Build CUDA preprocessor" OFF)
option(USE_VIC "Build VIC preprocessor (Jetson only)" OFF)

# 언어 설정 — CUDA는 옵션이 켜졌을 때만
if(USE_CUDA)
    project(edge_capture LANGUAGES CXX CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES 75 86 87)
    endif()
else()
    project(edge_capture LANGUAGES CXX)
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# ===== 의존성 =====
find_package(PkgConfig REQUIRED)
pkg_check_modules(GST REQUIRED
    gstreamer-1.0
    gstreamer-app-1.0)
find_package(OpenCV REQUIRED)
find_package(spdlog REQUIRED)

if(USE_CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()

# ===== 소스 수집 =====
set(EDGE_SOURCES
    src/main.cpp
    src/common/dotenv.cpp
    src/config/pipeline_config.cpp
    src/capture/frame_grabber.cpp
)

# preprocess 모듈
 list(APPEND EDGE_SOURCES
     src/preprocess/preprocessor_factory.cpp
     src/preprocess/cpu/cpu_preprocessor.cpp
 )

if(USE_CUDA)
    add_compile_definitions(USE_CUDA)
     list(APPEND EDGE_SOURCES
         src/preprocess/cuda/cuda_preprocessor.cpp
         src/preprocess/kernels/normalize.cu
     )
endif()

if(USE_VIC)
    add_compile_definitions(USE_VIC)
endif()

# ===== 타겟 =====
add_executable(edge_capture ${EDGE_SOURCES})

target_include_directories(edge_capture PRIVATE
    include
    ${GST_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS}
)

target_link_libraries(edge_capture PRIVATE
    ${GST_LIBRARIES}
    ${OpenCV_LIBS}
    spdlog::spdlog
    pthread
)

if(USE_CUDA)
    target_link_libraries(edge_capture PRIVATE
            CUDA::cudart
            CUDA::nppc
            CUDA::nppig
            CUDA::nppidei
    )
endif()

# ===== 빌드 정보 출력 =====
message(STATUS "================================")
message(STATUS "Build configuration:")
message(STATUS "  USE_CUDA: ${USE_CUDA}")
message(STATUS "  USE_VIC:  ${USE_VIC}")
if(USE_CUDA)
    message(STATUS "  CUDA arch: ${CMAKE_CUDA_ARCHITECTURES}")
endif()
message(STATUS "================================")