"""
YOLOv11n ONNX export script.

Downloads YOLOv11n weights (auto via ultralytics) and exports an ONNX model
suitable for TensorRT FP16 conversion.

Output:
    ../../models/yolov11n.onnx  (relative to this script's directory)

Design choices:
    - opset=17: TensorRT 10.x supports up to opset 19, opset 17 is the widely
      tested sweet spot. Higher isn't always better — newer ops may not have
      TRT plugins yet.
    - dynamic=False: Fixed batch=1, fixed 640x640 input. TRT engine builds
      faster and runs faster with static shapes. The edge pipeline only ever
      processes one frame at a time anyway.
    - simplify=True: Runs onnx-simplifier to collapse constant subgraphs.
      Smaller, faster TRT engine.
    - imgsz=640: Default YOLO input size. Our CudaPreprocessor (W2-E) already
      produces 640x640 tensors, so this matches.
    - NMS NOT included in ONNX: We do NMS in C++ later (W3-E). Including it
      in ONNX makes the graph harder to debug and locks us into specific NMS
      params at export time.

Run from inside the model_export venv:
    source venv/bin/activate
    python export_yolov11.py
"""

import sys
from pathlib import Path

from ultralytics import YOLO


def main() -> int:
    script_dir = Path(__file__).resolve().parent
    project_root = script_dir.parent.parent
    models_dir = project_root / "models"
    models_dir.mkdir(parents=True, exist_ok=True)

    print(f"[export] project root : {project_root}")
    print(f"[export] models dir   : {models_dir}")

    # 1) Load — ultralytics auto-downloads the .pt weights on first run
    #    Downloaded into the current working directory by default.
    print("[export] loading YOLOv11n (downloads on first run)...")
    model = YOLO("yolo11n.pt")

    # 2) Export to ONNX
    #    The returned path is where ultralytics wrote the file (next to the .pt).
    print("[export] exporting to ONNX (opset=17, static shape, simplified)...")
    exported_path_str = model.export(
        format="onnx",
        opset=17,
        dynamic=False,
        simplify=True,
        imgsz=640,
    )
    exported_path = Path(exported_path_str)
    print(f"[export] ultralytics wrote: {exported_path}")

    # 3) Move into our models/ directory with a predictable name
    target = models_dir / "yolov11n.onnx"
    if exported_path.resolve() != target.resolve():
        if target.exists():
            target.unlink()
        exported_path.rename(target)
    print(f"[export] final location  : {target}")
    print(f"[export] file size       : {target.stat().st_size / 1024 / 1024:.2f} MB")

    # 4) Quick structural check with onnx — catches corrupt exports early
    try:
        import onnx
        m = onnx.load(str(target))
        onnx.checker.check_model(m)
        print(f"[export] onnx.check_model: OK (ir={m.ir_version}, opset={m.opset_import[0].version})")

        # Print I/O shapes — useful to know what C++ side expects
        for inp in m.graph.input:
            shape = [d.dim_value for d in inp.type.tensor_type.shape.dim]
            print(f"[export] input  '{inp.name}': shape={shape}")
        for out in m.graph.output:
            shape = [d.dim_value for d in out.type.tensor_type.shape.dim]
            print(f"[export] output '{out.name}': shape={shape}")
    except Exception as e:
        print(f"[export] WARNING: onnx check failed: {e}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    sys.exit(main())