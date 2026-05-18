# Model Export Tools

Python utilities for exporting AI models to ONNX format for TensorRT consumption.

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## Usage

```bash
source venv/bin/activate
python export_yolov11.py
```

Output: `../../models/yolov11n.onnx`

## Notes

- `venv/` and the ultralytics-downloaded `yolo11n.pt` are gitignored.
- Output ONNX is also gitignored — regenerate by running the script.
- The script uses static shapes (batch=1, 640x640), opset 17, simplified graph.
  See `export_yolov11.py` docstring for design rationale.
- NMS is **not** included in the ONNX — handled in C++ in W3-E for flexibility.

## Verified output (2026-05-19)

| Field    | Value                                  |
|----------|----------------------------------------|
| Producer | pytorch / ultralytics 8.4.51           |
| Opset    | 17                                     |
| Input    | `images`  shape `[1, 3, 640, 640]`     |
| Output   | `output0` shape `[1, 84, 8400]`        |
| Size     | ~10 MB                                 |

## TensorRT engine build

After exporting ONNX, build a TensorRT FP16 engine:

```bash
./tools/model_export/build_trt_engine.sh
```

Output: `models/yolov11n.fp16.engine` (~7 MB)

The engine is GPU-architecture-specific — rebuild required on Jetson.

### Verified benchmarks

| Device       | Throughput | GPU latency (median) |
|--------------|------------|----------------------|
| MX450 (sm_75)| 134.7 qps  | 6.84 ms              |
| Jetson Orin  | TBD        | TBD                  |
