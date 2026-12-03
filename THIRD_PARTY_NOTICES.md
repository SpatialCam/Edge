# Third-party notices

모델 파일은 저장소에 포함하지 않는다. 아래 모델을 함께 배포할 때는 해당 고지를 같이 넣는다.

## YuNet face detection model (face_detection_yunet_2023mar.onnx)

- 출처: https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
  ("All files in this directory are licensed under MIT License")
- 쓰는 곳: `src/inference/yunet_face_scorer.cpp` (UnknownDetected 얼굴 사진 고르기, `FACE_MODEL`)
- 논문(인용 요청, 라이선스 조건 아님): Wu, Peng, Yu, "YuNet: A Tiny Millisecond-level Face Detector",
  Machine Intelligence Research, 2023.
- 학습 데이터 주의: 학습 데이터 WIDER FACE 는 비상업 연구용으로 공개된 데이터셋이다. 가중치는 MIT 로 배포되지만
  데이터 유래 위험은 남는다.

```
MIT License

Copyright (c) 2020 Shiqi Yu <shiqi.yu@gmail.com>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
