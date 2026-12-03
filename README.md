# Edge

SpatialCam 의 Jetson Orin Nano 엣지 파이프라인. GStreamer 캡처, YOLO + Depth Anything V2 병렬 추론, 3D 시공간 그래프 생성, gRPC 송신까지 담당.

## 기술 스택

- C++17, CMake 3.16+
- GStreamer 1.20+
- OpenCV 4.5.4+ (objdetect·dnn 모듈 필요 — cv::FaceDetectorYN)
- TensorRT, CUDA
- Redis (로컬 캐시)
- gRPC (서버 통신)

## 사전 요구사항

- NVIDIA Jetson Orin Nano Super 8GB (또는 동급)
- Ubuntu 22.04 / JetPack 6.x

## 빌드

```bash
git clone --recurse-submodules git@github.com:SpatialCam/Edge.git
cd Edge
# (TBD: 빌드 명령)
```

> `proto/` 는 [SpatialCam/Proto](https://github.com/SpatialCam/Proto) 를 git submodule 로 가져옴.

## 관련 저장소

- [SpatialCam org page](https://github.com/SpatialCam) — 전체 시스템 개요
- [Proto](https://github.com/SpatialCam/Proto) — 공유 gRPC 스키마
- [Server](https://github.com/SpatialCam/Server) — 백엔드
- [Docs](https://github.com/SpatialCam/Docs) — 설계 문서
