cmake_minimum_required(VERSION 3.18)

# ===== 빌드 옵션 =====
option(USE_CUDA "Build CUDA preprocessor" OFF)
option(USE_VIC "Build VIC preprocessor (Jetson only)" OFF)
option(ENABLE_VISUALIZATION "Draw detections + imshow (debug/dev only)" OFF)
option(USE_GRPC "Build gRPC transmitter (needs protobuf + gRPC C++)" OFF)
option(USE_REDIS "Build Redis event store (needs hiredis)" OFF)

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
# libcrypto(필수): transmit_security 가 CA 묶음을 OpenSSL 로 실제 파싱(PEM_read_bio_X509).
# gRPC 패키지는 런타임 libssl 만 끌어오므로 개발 헤더는 따로 설치해야 한다.
find_package(OpenSSL)
if(NOT OPENSSL_FOUND)
    message(FATAL_ERROR "OpenSSL development files not found (needed to validate the TLS CA bundle).\n"
                        "  Install them: sudo apt install libssl-dev")
endif()
set(EDGE_CRYPTO_LIBS OpenSSL::Crypto)

if(USE_GRPC)
    # protobuf/gRPC 는 빌드머신 설치 의존(엔진과 달리 GPU 아키텍처 종속은 아님).
    # 미설치면 USE_GRPC=OFF 로 두면 LoggingTransmitter 폴백으로 전체 빌드된다.
    find_package(Protobuf REQUIRED)
    find_package(gRPC CONFIG)
    if(NOT gRPC_FOUND)
        # apt 설치본은 CMake config 를 안 깔기도 함 → pkg-config 폴백
        pkg_check_modules(GRPCPP REQUIRED grpc++)
    endif()
    find_program(GRPC_CPP_PLUGIN grpc_cpp_plugin REQUIRED)

    # ---- proto -> C++ 생성 ----
    # 생성물은 빌드 디렉터리에만 둔다(레포 커밋 안 함). 툴체인 버전이 머신마다
    # 다르고(MX450 <-> Jetson), 생성 코드는 소스가 아니라 빌드 산출물이라서.
    set(PROTO_SRC_DIR ${CMAKE_CURRENT_SOURCE_DIR}/proto)
    set(PROTO_GEN_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
    file(MAKE_DIRECTORY ${PROTO_GEN_DIR})

    set(EDGE_PROTO ${PROTO_SRC_DIR}/edge_event.proto)
    set(PROTO_SRCS ${PROTO_GEN_DIR}/edge_event.pb.cc)
    set(PROTO_HDRS ${PROTO_GEN_DIR}/edge_event.pb.h)
    set(GRPC_SRCS  ${PROTO_GEN_DIR}/edge_event.grpc.pb.cc)
    set(GRPC_HDRS  ${PROTO_GEN_DIR}/edge_event.grpc.pb.h)

    add_custom_command(
        OUTPUT ${PROTO_SRCS} ${PROTO_HDRS} ${GRPC_SRCS} ${GRPC_HDRS}
        COMMAND ${Protobuf_PROTOC_EXECUTABLE}
        ARGS -I ${PROTO_SRC_DIR}
             --cpp_out=${PROTO_GEN_DIR}
             --grpc_out=${PROTO_GEN_DIR}
             --plugin=protoc-gen-grpc=${GRPC_CPP_PLUGIN}
             ${EDGE_PROTO}
        DEPENDS ${EDGE_PROTO}
        COMMENT "Generating C++ sources from edge_event.proto"
        VERBATIM)

    add_compile_definitions(USE_GRPC)
endif()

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
    src/graph/place.cpp
    # 같은 프레임 깊이 질의 (graph::IDepthQuery 구현) — CUDA 무관
    src/spatial/depth_sampler.cpp
    src/spatial/depth_map_query.cpp
    # identity 모듈 (정체성 갤러리 — CUDA 무관)
    src/identity/in_memory_profile_gallery.cpp
    src/identity/gallery_file.cpp
    src/identity/profile_sync_apply.cpp
    src/identity/unknown_id.cpp
    src/common/durable_file.cpp
)

# clip 모듈 (이벤트 클립 링/세션 — GStreamer 무관 / faststart MP4 mux — GStreamer appsrc·mp4mux /
# 녹화 조각 mux — appsrc·mpegtsmux, fMP4 는 fmp4_segment_muxer.cpp)
list(APPEND EDGE_SOURCES
    src/clip/clip_ring.cpp
    src/clip/clip_recorder.cpp
    src/clip/stay_recorder.cpp
    src/clip/mp4_muxer.cpp
    src/clip/segment_muxer.cpp
    src/clip/fmp4_segment_muxer.cpp
    src/clip/clip_spool.cpp
    src/clip/clip_uploader.cpp
    src/clip/clip_packager.cpp
    src/clip/stay_packager.cpp
)

# transmit 모듈. i_transmitter/logging_transmitter 는 header-only 라 소스 없음.
# gRPC 매핑/구현부만 USE_GRPC 로 가드 → OFF 여도 파이프라인 전체가 빌드된다.
# transmit_security: TLS/기기 비밀번호 설정 검증, grpc_status_policy: 상태 코드 분류 — 둘 다 grpc 무관
# (check 에서 gRPC 없이 시험).
# UnknownDetected 얼굴 사진(post-freeze F): YuNet(OpenCV objdetect, CPU) — CUDA 무관
list(APPEND EDGE_SOURCES src/inference/yunet_face_scorer.cpp)
# 서버→엣지 프로필 동기화(post-freeze G): 폴링 스레드는 gRPC 무관, gRPC source 는 USE_GRPC 에서만
list(APPEND EDGE_SOURCES src/transmit/profile_sync_agent.cpp)
list(APPEND EDGE_SOURCES src/transmit/transmit_security.cpp src/transmit/grpc_status_policy.cpp
                         src/transmit/auth_gate.cpp)
if(USE_GRPC)
    list(APPEND EDGE_SOURCES
        src/transmit/event_mapper.cpp
        src/transmit/grpc_client_agent.cpp
        src/transmit/grpc_channel.cpp
        src/transmit/grpc_clip_sender.cpp
        src/transmit/clip_header_mapper.cpp
        src/transmit/event_forwarder.cpp
        src/transmit/grpc_profile_source.cpp
        src/transmit/profile_change_mapper.cpp
        ${PROTO_SRCS}
        ${GRPC_SRCS}
    )
endif()

# 이벤트 영속 버퍼(Redis). hiredis 만 필요 — redis-server 는 실행 시 의존이며
# 없어도 빌드/기동은 된다(버퍼링만 꺼짐).
if(USE_REDIS)
    pkg_check_modules(HIREDIS REQUIRED hiredis)
    add_compile_definitions(USE_REDIS)
    list(APPEND EDGE_SOURCES src/transmit/redis_event_store.cpp)
endif()

if(USE_CUDA)
    add_compile_definitions(USE_CUDA)
     list(APPEND EDGE_SOURCES
         src/preprocess/cuda/cuda_preprocessor.cpp
         src/preprocess/kernels/normalize.cu
         src/inference/trt_yolo_engine.cpp
         src/inference/inference_pipeline.cpp
         src/inference/trt_depth_engine.cpp
         src/inference/depth_inference_pipeline.cpp
         src/spatial/pinhole_projector.cpp
         # Re-ID (REQ-02): crop 전처리 + TRT 엔진 + graph 용 Adapter
         src/preprocess/cuda/cuda_crop_preprocessor.cpp
         src/inference/trt_reid_engine.cpp
         src/inference/reid_inference_pipeline.cpp
         src/inference/cuda_reid_extractor.cpp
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
    ${EDGE_CRYPTO_LIBS}
    pthread
)

# 클립 경로 자가 검증: 캡처(tee → x264) → 링 → 세션 → faststart MP4 파일. 추론/CUDA/gRPC 불필요.
add_executable(clip_check
    tools/clip_check/clip_check.cpp
    src/common/dotenv.cpp
    src/config/pipeline_config.cpp
    src/capture/frame_grabber.cpp
    src/clip/clip_ring.cpp
    src/clip/clip_recorder.cpp
    src/clip/mp4_muxer.cpp
)
target_include_directories(clip_check PRIVATE include ${GST_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(clip_check PRIVATE ${GST_LIBRARIES} ${OpenCV_LIBS} spdlog::spdlog pthread)

# 클립 mux 자가 검증(자동): videotestsrc → x264enc 로 만든 진짜 H.264 패킷 → muxMp4 → verifyMp4Samples,
# 손상시킨 파일 거부, 임시 디렉터리 권한·부모 검사. 카메라·모델·CUDA·서버·.env 불필요
# (gst-plugins-base videotestsrc + -ugly x264enc + -good mp4mux + -bad h264parse·mpegtsmux 필요 — edge_capture 와 같음).
# 녹화 조각(muxSegment: TS)도 여기서: 조각 3개의 구조·run 기준 PTS 연속·손상 거부·형식 전환.
add_executable(clip_mux_check
    tools/clip_mux_check/clip_mux_check.cpp
    src/clip/mp4_muxer.cpp
    src/clip/segment_muxer.cpp
    src/clip/fmp4_segment_muxer.cpp
    src/clip/stay_packager.cpp
    src/clip/clip_spool.cpp
)
target_include_directories(clip_mux_check PRIVATE include ${GST_INCLUDE_DIRS})
target_link_libraries(clip_mux_check PRIVATE ${GST_LIBRARIES} spdlog::spdlog pthread)

# fMP4 녹화 조각 자가 검증(자동): 운영 인코더 설정의 진짜 H.264 패킷 → muxSegment(fmp4) → verifyFmp4Segment,
# 배치·init 동일·run 기준 tfdt 연속·거부, ffmpeg/ffprobe 가 있으면 디코드(조각 단독 · EXT-X-MAP BYTERANGE 재생 목록).
# --sample <dir> 로 브라우저 시험용 견본(fMP4 + TS)을 만든다. 카메라·모델·CUDA·서버·.env 불필요.
add_executable(fmp4_segment_check
    tools/fmp4_segment_check/fmp4_segment_check.cpp
    src/clip/segment_muxer.cpp
    src/clip/fmp4_segment_muxer.cpp
)
target_include_directories(fmp4_segment_check PRIVATE include ${GST_INCLUDE_DIRS})
target_link_libraries(fmp4_segment_check PRIVATE ${GST_LIBRARIES} pthread)

# 프로필 동기화 폴링 스레드 자가 검증(post-freeze G): 가짜 source + 갤러리 적용. gRPC·서버 불필요.
add_executable(profile_sync_check
    tools/profile_sync_check/profile_sync_check.cpp
    src/transmit/profile_sync_agent.cpp
    src/identity/profile_sync_apply.cpp
    src/identity/in_memory_profile_gallery.cpp
    src/identity/unknown_id.cpp
)
target_include_directories(profile_sync_check PRIVATE include)
target_link_libraries(profile_sync_check PRIVATE spdlog::spdlog pthread)

# YuNet 얼굴 점수 자가 검증(post-freeze F): 점수 계산 + 모델 로드(있으면). 합성 입력만.
add_executable(face_check
    tools/face_check/face_check.cpp
    src/inference/yunet_face_scorer.cpp
)
target_include_directories(face_check PRIVATE include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(face_check PRIVATE ${OpenCV_LIBS})

# depth–YOLO join 판정 자가 검증: 가짜 YOLO 큐 + 가짜 시계 → common::joinDepth (같은 프레임이 늦게 도착, timeout,
# 느린 depth, 큐 drop) + 실제 BoundedQueue 의 front_apply·wait_nonempty_for. 헤더만 쓴다 — 외부 라이브러리 불필요.
add_executable(join_check tools/join_check/join_check.cpp)
target_include_directories(join_check PRIVATE include)
target_link_libraries(join_check PRIVATE pthread)

# 클립 병합 자가 검증(post-freeze D): 합성 패킷 → ClipRecorder → extra_event_ids. GStreamer·서버 불필요.
add_executable(clip_merge_check
    tools/clip_merge_check/clip_merge_check.cpp
    src/clip/clip_ring.cpp
    src/clip/clip_recorder.cpp
)
target_include_directories(clip_merge_check PRIVATE include)
target_link_libraries(clip_merge_check PRIVATE spdlog::spdlog pthread)

# 체류 전체 영상(카메라 연속 녹화 조각) 자가 검증: 합성 패킷 → ClipRecorder 의 링 + StayRecorder → 조각.
# 조각 이어짐·키프레임 시작·episode_ids·체류 상한·중단·run 경계. 카메라·GStreamer·서버 불필요.
add_executable(clip_stay_check
    tools/clip_stay_check/clip_stay_check.cpp
    src/clip/clip_ring.cpp
    src/clip/clip_recorder.cpp
    src/clip/stay_recorder.cpp
)
target_include_directories(clip_stay_check PRIVATE include)
target_link_libraries(clip_stay_check PRIVATE spdlog::spdlog pthread)

# MJPEG 프레임 가드 자가 검증: JPEG 파일 주입(깨진/1080p/720p) → FrameGrabber → drop 개수. 카메라·Jetson 불필요
# (HW 디코더 대신 jpegdec). gst-plugins-good(multifilesrc, jpegdec) + -bad(jpegparse) 필요.
add_executable(mjpeg_guard_check
    tools/mjpeg_guard_check/mjpeg_guard_check.cpp
    src/config/pipeline_config.cpp
    src/capture/frame_grabber.cpp
)
target_include_directories(mjpeg_guard_check PRIVATE include ${GST_INCLUDE_DIRS} ${OpenCV_INCLUDE_DIRS})
target_link_libraries(mjpeg_guard_check PRIVATE ${GST_LIBRARIES} ${OpenCV_LIBS} spdlog::spdlog pthread)

# 장면 동반 대상(Event.present) 자가 검증: 합성 Detection → SpatioTemporalGraph(가짜 Re-ID/갤러리) → present.
# USE_GRPC 면 toDto/encode → EventDTO 파싱 round-trip 까지. 카메라·모델·CUDA·서버 불필요.
add_executable(scene_check
    tools/scene_check/scene_check.cpp
    src/graph/object_tracker.cpp
    src/graph/spatio_temporal_graph.cpp
    src/graph/place.cpp
    src/spatial/depth_sampler.cpp
    src/spatial/depth_map_query.cpp
    src/identity/in_memory_profile_gallery.cpp
    src/identity/profile_sync_apply.cpp
    src/identity/unknown_id.cpp
)
target_include_directories(scene_check PRIVATE include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(scene_check PRIVATE ${OpenCV_LIBS} spdlog::spdlog)
if(USE_GRPC)
    target_sources(scene_check PRIVATE src/transmit/event_mapper.cpp src/transmit/profile_change_mapper.cpp
                                       src/transmit/clip_header_mapper.cpp ${PROTO_SRCS})
    target_include_directories(scene_check PRIVATE ${PROTO_GEN_DIR})
    target_link_libraries(scene_check PRIVATE protobuf::libprotobuf)
endif()

# 화면 속 주체 억제(GRAPH_SCREEN_SUPPRESS) 자가 검증: 합성 tv + 사람 Detection → SpatioTemporalGraph(가짜 Re-ID/갤러리).
# --dump 는 스위치 끔의 이벤트·debug 로그(동결본 빌드와 diff 용). 카메라·모델·CUDA·서버 불필요.
add_executable(screen_check
    tools/screen_check/screen_check.cpp
    src/graph/object_tracker.cpp
    src/graph/spatio_temporal_graph.cpp
    src/graph/place.cpp
)
target_include_directories(screen_check PRIVATE include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(screen_check PRIVATE ${OpenCV_LIBS} spdlog::spdlog)

# Unknown 무작위 id / 갤러리 파일 자가 검증: id 형식·중복·충돌 재생성, 다른 프로세스·kill -9 뒤 독립,
# 예전 unknown-N 과 섞인 갤러리 왕복, durable 저장. 카메라·모델·CUDA·GStreamer 불필요 (OpenCV core 는 YAML 용).
add_executable(identity_check
    tools/identity_check/identity_check.cpp
    src/identity/in_memory_profile_gallery.cpp
    src/identity/gallery_file.cpp
    src/identity/profile_sync_apply.cpp
    src/identity/unknown_id.cpp
    src/common/durable_file.cpp
    src/config/pipeline_config.cpp
)
target_include_directories(identity_check PRIVATE include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(identity_check PRIVATE ${OpenCV_LIBS} spdlog::spdlog)

# 전송 보안 자가 검증: 비밀번호 파일/CA 묶음/설정 조합 규칙, 상태 코드 분류, 인증 거부 시 forwarder/uploader
# 보관·재시도(가짜 sender). gRPC 서버·Redis·카메라·모델 불필요 (graph 소스는 Event/describe 용).
add_executable(transmit_auth_check
    tools/transmit_auth_check/transmit_auth_check.cpp
    src/transmit/transmit_security.cpp
    src/transmit/grpc_status_policy.cpp
    src/transmit/auth_gate.cpp
    src/transmit/event_forwarder.cpp
    src/clip/clip_spool.cpp
    src/clip/clip_uploader.cpp
    src/graph/object_tracker.cpp
    src/graph/spatio_temporal_graph.cpp
    src/graph/place.cpp
)
target_include_directories(transmit_auth_check PRIVATE include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(transmit_auth_check PRIVATE ${OpenCV_LIBS} spdlog::spdlog ${EDGE_CRYPTO_LIBS} pthread)

if(USE_GRPC)
    # 생성 헤더는 빌드 디렉터리에 있으므로 include path 추가
    target_include_directories(edge_capture PRIVATE ${PROTO_GEN_DIR})
    if(gRPC_FOUND)
        target_link_libraries(edge_capture PRIVATE gRPC::grpc++ protobuf::libprotobuf)
    else()
        target_include_directories(edge_capture PRIVATE ${GRPCPP_INCLUDE_DIRS})
        target_link_libraries(edge_capture PRIVATE ${GRPCPP_LIBRARIES} ${Protobuf_LIBRARIES})
    endif()

    # gRPC 전송 probe: .env 설정 + 실제 sender 로 RPC 를 보내 분류·지연 출력 (TLS/인증 목 서버 시험, Jetson
    # TLS/평문 지연 비교). 카메라·모델·GStreamer 불필요.
    add_executable(grpc_auth_probe
        tools/grpc_auth_probe/grpc_auth_probe.cpp
        src/common/dotenv.cpp
        src/config/pipeline_config.cpp
        src/transmit/transmit_security.cpp
        src/transmit/grpc_status_policy.cpp
        src/transmit/grpc_channel.cpp
        src/transmit/grpc_client_agent.cpp
        src/transmit/grpc_clip_sender.cpp
        src/transmit/clip_header_mapper.cpp
        ${PROTO_SRCS}
        ${GRPC_SRCS}
    )
    target_include_directories(grpc_auth_probe PRIVATE include ${PROTO_GEN_DIR})
    target_link_libraries(grpc_auth_probe PRIVATE spdlog::spdlog ${EDGE_CRYPTO_LIBS})
    if(gRPC_FOUND)
        target_link_libraries(grpc_auth_probe PRIVATE gRPC::grpc++ protobuf::libprotobuf)
    else()
        target_include_directories(grpc_auth_probe PRIVATE ${GRPCPP_INCLUDE_DIRS})
        target_link_libraries(grpc_auth_probe PRIVATE ${GRPCPP_LIBRARIES} ${Protobuf_LIBRARIES})
    endif()
endif()

if(USE_REDIS)
    target_include_directories(edge_capture PRIVATE ${HIREDIS_INCLUDE_DIRS})
    target_link_libraries(edge_capture PRIVATE ${HIREDIS_LIBRARIES})

    # RedisEventStore 자가 검증 + 지연 측정 (redis-server 필요). GStreamer/CUDA 불필요.
    add_executable(event_store_check
        tools/event_store_check/event_store_check.cpp
        src/transmit/redis_event_store.cpp
    )
    target_include_directories(event_store_check PRIVATE include ${HIREDIS_INCLUDE_DIRS})
    target_link_libraries(event_store_check PRIVATE ${HIREDIS_LIBRARIES} spdlog::spdlog)
endif()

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

    # ---- R2: Re-ID 검증 도구 (edge_capture 와 분리) ----
    # tensor 모드(R2a): TRT 엔진만 돌려 ORT 와 비교.
    # crop 모드(R2b): C++ crop 전처리 + 엔진, 전처리 텐서 덤프 + crop 당 지연 측정.
    # GStreamer 불필요. R3 에서 Re-ID 소스는 EDGE_SOURCES 로도 들어간다.
    add_executable(reid_check
        tools/reid_check/reid_check.cpp
        src/inference/trt_reid_engine.cpp
        src/inference/reid_inference_pipeline.cpp
        src/preprocess/cuda/cuda_crop_preprocessor.cpp
        src/preprocess/kernels/normalize.cu
    )
    target_include_directories(reid_check PRIVATE include ${TRT_INCLUDE_DIR} ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(reid_check PRIVATE
        CUDA::cudart
        CUDA::nppc
        CUDA::nppig
        CUDA::nppidei
        ${OpenCV_LIBS}
        spdlog::spdlog
        ${TRT_NVINFER}
    )
endif()

# ===== 빌드 정보 출력 =====
message(STATUS "================================")
message(STATUS "Build configuration:")
message(STATUS "  USE_CUDA: ${USE_CUDA}")
message(STATUS "  USE_VIC:  ${USE_VIC}")
message(STATUS "  VISUALIZATION: ${ENABLE_VISUALIZATION}")
message(STATUS "  USE_GRPC:      ${USE_GRPC}")
message(STATUS "  USE_REDIS:     ${USE_REDIS}")
if(USE_GRPC)
    message(STATUS "  protoc:          ${Protobuf_PROTOC_EXECUTABLE}")
    message(STATUS "  grpc_cpp_plugin: ${GRPC_CPP_PLUGIN}")
    message(STATUS "  proto gen dir:   ${PROTO_GEN_DIR}")
endif()
if(USE_CUDA)
    message(STATUS "  CUDA arch:       ${CMAKE_CUDA_ARCHITECTURES}")
    message(STATUS "  TensorRT lib:    ${TRT_NVINFER}")
    message(STATUS "  TefensorRT inc:    ${TRT_INCLUDE_DIR}")
endif()
message(STATUS "================================")