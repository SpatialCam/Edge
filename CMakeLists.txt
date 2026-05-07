cmake_minimum_required(VERSION 3.16)
project(edge_capture CXX)
set(CMAKE_CXX_STANDARD 17)

find_package(PkgConfig REQUIRED)
pkg_check_modules(GST REQUIRED
    gstreamer-1.0
    gstreamer-app-1.0)
find_package(OpenCV REQUIRED)
find_package(spdlog REQUIRED)

add_executable(edge_capture
    src/main.cpp
    src/config/pipeline_config.cpp
    src/capture/frame_grabber.cpp
    src/common/dotenv.cpp
        src/common/logger.hpp
)

target_include_directories(edge_capture PRIVATE
    include
    ${GST_INCLUDE_DIRS}
    ${OpenCV_INCLUDE_DIRS})

target_link_libraries(edge_capture PRIVATE
    ${GST_LIBRARIES}
    ${OpenCV_LIBS}
    spdlog::spdlog
    pthread)