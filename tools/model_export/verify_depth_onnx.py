#!/usr/bin/env python3
"""
W4-A 검증: export 된 ONNX 의 입출력 shape 가 정적 518 인지 확인.
TRT 변환 전에 여기서 걸러야 W4-B 에서 안 헤맴.
"""
import argparse
import os
import sys

import onnx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="models/depth_anything_v2_vits.onnx")
    args = ap.parse_args()

    # --- 파일 크기 체크: Small FP32 ONNX 는 ~90MB 여야 정상. ---
    size_mb = os.path.getsize(args.onnx) / 1e6
    print(f"[*] 파일 크기: {size_mb:.1f} MB")
    if size_mb < 20:
        print(f"    [FAIL] {size_mb:.1f}MB 는 너무 작음 -> weight 가 안 박힘.", file=sys.stderr)
        print("           export 가 실패를 삼킨 것. opset/exporter 경로 확인 필요.", file=sys.stderr)
        sys.exit(1)

    m = onnx.load(args.onnx)
    onnx.checker.check_model(m)
    print(f"[OK] ONNX 구조 유효: {args.onnx}")

    # --- weight(initializer) 개수 체크 ---
    n_init = len(m.graph.initializer)
    print(f"[*] initializer(weight) 개수: {n_init}")
    if n_init < 50:
        print(f"    [FAIL] weight 텐서가 너무 적음({n_init}) -> 가중치 누락 의심.", file=sys.stderr)
        sys.exit(1)

    def shape_of(value_info):
        dims = []
        for d in value_info.type.tensor_type.shape.dim:
            dims.append(d.dim_value if d.dim_value > 0 else d.dim_param or "?")
        return dims

    ok = True
    for inp in m.graph.input:
        s = shape_of(inp)
        print(f"    input  {inp.name}: {s}")
        if s != [1, 3, 518, 518]:
            print(f"    [WARN] 입력이 [1,3,518,518] 아님 -> 동적이거나 사이즈 틀림", file=sys.stderr)
            ok = False
    for out in m.graph.output:
        print(f"    output {out.name}: {shape_of(out)}")

    if ok:
        print("[OK] 입력 정적 518x518 확인 -> W4-B (trtexec) 진행 가능")
    else:
        print("[FAIL] shape 점검 필요. dynamic_axes 가 None 이었는지 확인.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()