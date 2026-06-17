cmake_minimum_required(VERSION 3.18)

# ===== 빌드 옵션 =====
option(USE_CUDA "Build CUDA preprocessor" OFF)
option(USE_VIC "Build VIC preprocessor (Jetson only)" OFF)
option(ENABLE_VISUALIZATION "Draw detections + imshow (debug/dev only)" OFF)

# 언어 설정 — CUDA는 옵션이 켜졌을 때만
if(USE_CUDA)
    # project() 호출 전에 박아야 자동 기본값(52) 설정을 막을 수 있음
    set(CMAKE_CUDA_ARCHITECTURES 75 86 87)
    project(edge_capture LANGUAGES CXX CUDA)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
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
    # TensorRT (apt deb install — find_package 공식 지원 없음)
    find_path(TRT_INCLUDE_DIR NvInfer.h
        HINTS /usr/include/x86_64-linux-gnu
        REQUIRED
    )
    find_library(TRT_NVINFER nvinfer
        HINTS /usr/lib/x86_64-linux-gnu
        REQUIRED
    )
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

# inference 모듈 (후처리 — CUDA 무관, OpenCV만)
list(APPEND EDGE_SOURCES
    src/inference/detection.cpp
)

# graph 모듈 (트래킹/이벤트 - CUDA 무관, OpenCV만)
list(APPEND EDGE_SOURCES
    src/graph/object_tracker.cpp
    src/graph/spatio_temporal_graph.cpp
)

if(USE_CUDA)
    add_compile_definitions(USE_CUDA)
     list(APPEND EDGE_SOURCES
         src/preprocess/cuda/cuda_preprocessor.cpp
         src/preprocess/kernels/normalize.cu
         src/inference/trt_yolo_engine.cpp
         src/inference/inference_pipeline.cpp
         src/inference/trt_depth_engine.cpp
         src/inference/depth_inference_pipeline.cpp
         src/spatial/depth_sampler.cpp
         src/spatial/pinhole_projector.cpp
     )
endif()

if(USE_VIC)
    add_compile_definitions(USE_VIC)
endif()

if(ENABLE_VISUALIZATION)
    add_compile_definitions(ENABLE_VISUALIZATION)
    message(STATUS " VISUALIZATION: ON (debug build)")
endif ()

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
    target_link_directories(edge_capture PRIVATE
        ${TRT_INCLUDE_DIR}
    )
    target_link_libraries(edge_capture PRIVATE
            CUDA::cudart
            CUDA::nppc
            CUDA::nppig
            CUDA::nppidei
            ${TRT_NVINFER}
    )
endif()

# ===== 빌드 정보 출력 =====
message(STATUS "================================")
message(STATUS "Build configuration:")
message(STATUS "  USE_CUDA: ${USE_CUDA}")
message(STATUS "  USE_VIC:  ${USE_VIC}")
message(STATUS "  VISUALIZATION: ${ENABLE_VISUALIZATION}")   # ← 추가
if(USE_CUDA)
    message(STATUS "  CUDA arch:       ${CMAKE_CUDA_ARCHITECTURES}")
    message(STATUS "  TensorRT lib:    ${TRT_NVINFER}")
    message(STATUS "  TensorRT inc:    ${TRT_INCLUDE_DIR}")
endif()
message(STATUS "================================")