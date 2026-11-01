#!/usr/bin/env python3
"""
R1 검증: export 된 Re-ID ONNX 가 C++ 쪽 계약(정적 1x3x256x128 -> 1x512)을
지키는지 확인. TRT 변환 전에 여기서 거른다 (verify_depth_onnx.py 와 같은 역할).
"""
import argparse
import os
import sys

import onnx

EXPECT_IN = [1, 3, 256, 128]
EXPECT_OUT = [1, 512]


def shape_of(value_info):
    dims = []
    for d in value_info.type.tensor_type.shape.dim:
        dims.append(d.dim_value if d.dim_value > 0 else d.dim_param or "?")
    return dims


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", default="models/osnet_x1_0.onnx")
    args = ap.parse_args()

    # --- 파일 크기: OSNet x1.0 FP32 는 ~9MB 가 정상 ---
    size_mb = os.path.getsize(args.onnx) / 1e6
    print(f"[*] 파일 크기: {size_mb:.1f} MB")
    if size_mb < 3:
        print(f"    [FAIL] {size_mb:.1f}MB 는 너무 작음 -> weight 가 안 박힘.", file=sys.stderr)
        sys.exit(1)

    m = onnx.load(args.onnx)
    onnx.checker.check_model(m)
    print(f"[OK] ONNX 구조 유효: {args.onnx} (opset {m.opset_import[0].version})")

    n_init = len(m.graph.initializer)
    print(f"[*] initializer(weight) 개수: {n_init}")
    if n_init < 50:
        print(f"    [FAIL] weight 텐서가 너무 적음({n_init}) -> 가중치 누락 의심.", file=sys.stderr)
        sys.exit(1)

    ok = True
    if len(m.graph.input) != 1 or len(m.graph.output) != 1:
        print("    [FAIL] 입출력이 각 1개가 아님 (C++ 엔진은 텐서 2개만 바인딩)", file=sys.stderr)
        ok = False
    for inp in m.graph.input:
        s = shape_of(inp)
        print(f"    input  {inp.name}: {s}")
        if s != EXPECT_IN:
            print(f"    [FAIL] 입력이 {EXPECT_IN} 아님 -> 동적이거나 사이즈 틀림", file=sys.stderr)
            ok = False
    for out in m.graph.output:
        s = shape_of(out)
        print(f"    output {out.name}: {s}")
        if s != EXPECT_OUT:
            print(f"    [FAIL] 출력이 {EXPECT_OUT} 아님", file=sys.stderr)
            ok = False

    # TRT 지원 여부를 미리 알 수 있게 연산자 종류 출력 (InstanceNormalization 등)
    ops = sorted({n.op_type for n in m.graph.node})
    print(f"[*] 연산자 {len(ops)}종: {', '.join(ops)}")

    if ok:
        print(f"[OK] 계약 확인 {EXPECT_IN} -> {EXPECT_OUT} -> build_reid_engine.sh 진행 가능")
    else:
        sys.exit(1)


if __name__ == "__main__":
    main()