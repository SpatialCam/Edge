#!/usr/bin/env python3
"""
기기 인증(TLS + x-camera-id / x-device-secret)을 흉내 내는 EdgeEventService 목 서버. 시험 전용.

실서버(Spring Boot interceptor)가 지킬 계약을 그대로 흉내 낸다:
  - 모든 RPC 의 metadata 를 handler 전에 검사한다(클립 스트림은 본문을 읽기 전에 거부).
      x-camera-id 가 등록 기기(--camera-id)가 아니거나 x-device-secret 이 틀리면 → UNAUTHENTICATED
  - 인증된 뒤, 본문 camera_id(EventDTO.camera_id / ClipHeader.camera_id)가 인증된 기기와 다르면
      → PERMISSION_DENIED (그 레코드만의 문제)
  - 정상이면 ack(accepted=true). event_id 중복은 DUP 으로 표시하고 ack.

비밀번호는 --secret-file 을 요청마다 다시 읽는다 → 서버 쪽 비밀번호 교체(틀림 → 맞음)를 재시작 없이 시험.
--accept-any 는 metadata 검사를 끈다(평문 회귀용, 예전 mock_server 와 같은 동작).
--inject-status CODE 는 인증보다 먼저 모든 RPC 를 그 상태로 끝낸다 — nginx/서버 장애가 엣지에 어떤 상태로 보이고
엣지가 그걸 어떻게 처리하는지(보관/dead-letter) 시험. gRPC 의 HTTP→status 매핑(grpc doc/http-grpc-status-mapping.md):
  400→INTERNAL, 401→UNAUTHENTICATED, 403→PERMISSION_DENIED, 404→UNIMPLEMENTED, 429/502/503/504→UNAVAILABLE, 그 외→UNKNOWN

stub 은 시작할 때 <repo>/proto/edge_event.proto 에서 임시 폴더로 생성한다(생성물을 레포에 두지 않음).

실행 예:
  tools/grpc_auth_mock/make_test_certs.sh /tmp/sc-certs
  install -m 600 /dev/null /tmp/sc-secret && printf '%s\\n' 'Ab-_0123456789xyzXYZ_-aQ' > /tmp/sc-secret
  python3 tools/grpc_auth_mock/grpc_auth_mock.py --port 50443 \\
      --cert /tmp/sc-certs/server.pem --key /tmp/sc-certs/server.key \\
      --camera-id cam-dev-1 --secret-file /tmp/sc-secret
  python3 tools/grpc_auth_mock/grpc_auth_mock.py --port 50051 --plaintext --accept-any
종료: Ctrl-C (SIGINT/SIGTERM) → 통계 출력.
"""

import argparse
import atexit
import collections
import csv
import datetime as dt
import importlib
import pathlib
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
from concurrent import futures

import grpc

REPO = pathlib.Path(__file__).resolve().parents[2]


def load_stubs():
    out = tempfile.mkdtemp(prefix="grpc_auth_mock_")
    atexit.register(shutil.rmtree, out, True)   # 생성한 stub 폴더는 종료 시 지운다
    proto_dir = REPO / "proto"
    subprocess.run([sys.executable, "-m", "grpc_tools.protoc", f"-I{proto_dir}", f"--python_out={out}",
                    f"--grpc_python_out={out}", str(proto_dir / "edge_event.proto")], check=True)
    sys.path.insert(0, out)
    return importlib.import_module("edge_event_pb2"), importlib.import_module("edge_event_pb2_grpc")


pb, pb_grpc = load_stubs()

lock = threading.Lock()
stats = collections.Counter()


def now():
    return dt.datetime.now().strftime("%H:%M:%S.%f")[:-3]


def log(msg):
    print(f"{now()} {msg}", flush=True)


def count(key):
    with lock:
        stats[key] += 1


def method_name(full):
    return full.rsplit("/", 1)[-1]


class AuthInterceptor(grpc.ServerInterceptor):
    def __init__(self, args):
        self.args = args

    def expected_secret(self):
        with open(self.args.secret_file, "r", encoding="ascii") as f:
            return f.read().rstrip("\r\n")

    def check(self, md):
        if self.args.accept_any:
            return True, ""
        cam = md.get("x-camera-id")
        sec = md.get("x-device-secret")
        if cam is None or sec is None:
            return False, "missing device credentials"
        if cam != self.args.camera_id:
            return False, "unknown device"
        if sec != self.expected_secret():
            return False, "invalid device credentials"
        return True, ""

    @staticmethod
    def aborting(handler, code, why):
        def abort_unary(request, context):
            context.abort(code, why)

        def abort_stream(request_iterator, context):
            context.abort(code, why)   # 스트림 본문을 읽지 않는다

        if handler is not None and handler.request_streaming:
            return grpc.stream_unary_rpc_method_handler(abort_stream)
        return grpc.unary_unary_rpc_method_handler(abort_unary)

    def intercept_service(self, continuation, details):
        md = {k: v for k, v in details.invocation_metadata}
        name = method_name(details.method)
        if self.args.inject_status:
            # 프록시/서버 장애 흉내: 인증보다 먼저 (nginx 가 upstream 전에 끊는 것과 같은 위치)
            code = grpc.StatusCode[self.args.inject_status]
            count(f"{name}:INJECTED_{self.args.inject_status}")
            log(f"{name:16s} injected {self.args.inject_status}")
            return self.aborting(continuation(details), code, f"injected {self.args.inject_status}")
        ok, why = self.check(md)
        if ok:
            return continuation(details)
        count(f"{name}:UNAUTHENTICATED")
        # 비밀번호 값은 로그에 남기지 않는다 (실서버도 마찬가지여야 함)
        log(f"{name:16s} UNAUTHENTICATED ({why}) camera={md.get('x-camera-id')!r} "
            f"secret={'present' if 'x-device-secret' in md else 'absent'}")
        return self.aborting(continuation(details), grpc.StatusCode.UNAUTHENTICATED, why)


class Service(pb_grpc.EdgeEventServiceServicer):
    def __init__(self, args):
        self.args = args
        self.seen = set()

    def authed_camera(self, context):
        md = {k: v for k, v in context.invocation_metadata()}
        return md.get("x-camera-id")

    def SendMetadata(self, request, context):
        authed = self.authed_camera(context)
        if not self.args.accept_any and request.camera_id != authed:
            count("SendMetadata:PERMISSION_DENIED")
            log(f"SendMetadata     PERMISSION_DENIED body camera={request.camera_id!r} != {authed!r} "
                f"id={request.event_id}")
            context.abort(grpc.StatusCode.PERMISSION_DENIED, "camera_id in message does not match device")
        with lock:
            dup = request.event_id in self.seen
            self.seen.add(request.event_id)
        count("SendMetadata:OK" + (":DUP" if dup else ""))
        log(f"SendMetadata     OK{' DUP' if dup else ''} id={request.event_id} camera={request.camera_id}")
        if len(request.places):
            rel = {1: "ON", 2: "IN_FRONT"}
            log("                 places: " + ", ".join(
                f"{p.class_id}:{rel.get(p.relation, p.relation)}@{p.box.x},{p.box.y},{p.box.width}x{p.box.height}"
                for p in request.places))
        if self.events_csv and not dup:
            self.write_event(request)
        return pb.Ack(accepted=True)

    def write_event(self, r):
        """--events-csv: 이벤트 1건 = 1줄 (파편화 비교용 — 서버 DB 없이 분당 episode·Transit·dwell 을 센다)."""
        kind = r.WhichOneof("payload") or ""
        phase = dwell = episode = tend = ""
        f = t = a = None
        m3 = ""
        if kind == "loitering":
            phase = pb.LoiteringPhase.Name(r.loitering.phase).replace("LOITERING_PHASE_", "")
            dwell = f"{r.loitering.dwell_sec:.2f}"
            episode = r.loitering.episode_id
            a = r.loitering.anchor
            m3 = int(r.loitering.metric_3d)
        elif kind == "transit":
            tend = pb.TransitEnd.Name(r.transit.end).replace("TRANSIT_END_", "")
            f, t = getattr(r.transit, "from"), r.transit.to
            m3 = int(r.transit.metric_3d)
        def xyz(p):
            return ["", "", ""] if p is None else [f"{p.x:.4f}", f"{p.y:.4f}", f"{p.z:.4f}"]
        row = [r.event_id, str(r.wall_time_unix_ms), pb.EventType.Name(r.type).replace("EVENT_TYPE_", ""), phase,
               episode, dwell, str(r.track_id), str(r.class_id), r.profile_id, tend, *xyz(f), *xyz(t), *xyz(a),
               str(m3), r.semantic_tag]
        with lock:
            # csv 모듈이 쉼표·따옴표·줄바꿈을 표준 방식으로 감싼다 (태그 안의 " 도 그대로 보존)
            csv.writer(self.events_csv, lineterminator="\n").writerow(row)
            self.events_csv.flush()

    def StreamVideoClip(self, request_iterator, context):
        authed = self.authed_camera(context)
        header = None
        total = 0
        for chunk in request_iterator:
            if chunk.HasField("header"):
                if header is not None:
                    context.abort(grpc.StatusCode.INVALID_ARGUMENT, "second header")
                header = chunk.header
                if not self.args.accept_any and header.camera_id != authed:
                    count("StreamVideoClip:PERMISSION_DENIED")
                    log(f"StreamVideoClip  PERMISSION_DENIED body camera={header.camera_id!r} != {authed!r} "
                        f"id={header.event_id}")
                    context.abort(grpc.StatusCode.PERMISSION_DENIED, "camera_id in clip does not match device")
            else:
                if header is None:
                    context.abort(grpc.StatusCode.INVALID_ARGUMENT, "data before header")
                total += len(chunk.data)
        if header is None:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, "empty stream")
        if total != header.total_bytes:
            count("StreamVideoClip:INCOMPLETE")
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"got {total} of {header.total_bytes} bytes")
        count("StreamVideoClip:OK")
        log(f"StreamVideoClip  OK id={header.event_id} camera={header.camera_id} {total} bytes")
        return pb.Ack(accepted=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=50443)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--plaintext", action="store_true", help="TLS 없이 (평문 회귀용)")
    ap.add_argument("--cert", help="서버 인증서 PEM (TLS)")
    ap.add_argument("--key", help="서버 개인키 PEM (TLS)")
    ap.add_argument("--camera-id", default="cam-dev-1", help="등록된 기기 id")
    ap.add_argument("--secret-file", help="등록된 기기 비밀번호 파일 (요청마다 다시 읽음)")
    ap.add_argument("--accept-any", action="store_true", help="metadata 검사 끔")
    ap.add_argument("--events-csv", help="받은 이벤트(SendMetadata OK)를 CSV 로 기록 (파편화 비교용)")
    ap.add_argument("--inject-status", choices=[c.name for c in grpc.StatusCode if c.name != "OK"],
                    help="모든 RPC 를 인증 전에 이 상태로 끝냄 (프록시/서버 장애 흉내)")
    args = ap.parse_args()
    if not args.accept_any and not args.secret_file:
        ap.error("--secret-file is required unless --accept-any")
    if not args.plaintext and not (args.cert and args.key):
        ap.error("--cert and --key are required unless --plaintext")

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=8), interceptors=[AuthInterceptor(args)])
    service = Service(args)
    service.events_csv = None
    if args.events_csv:
        service.events_csv = open(args.events_csv, "w", encoding="utf-8")
        service.events_csv.write("event_id,wall_ms,type,phase,episode_id,dwell_sec,track_id,class_id,profile_id,"
                                 "transit_end,from_x,from_y,from_z,to_x,to_y,to_z,anchor_x,anchor_y,anchor_z,"
                                 "metric_3d,semantic_tag\n")
    pb_grpc.add_EdgeEventServiceServicer_to_server(service, server)
    addr = f"{args.host}:{args.port}"
    if args.plaintext:
        bound = server.add_insecure_port(addr)
    else:
        creds = grpc.ssl_server_credentials([(pathlib.Path(args.key).read_bytes(),
                                              pathlib.Path(args.cert).read_bytes())])
        bound = server.add_secure_port(addr, creds)
    if bound == 0:
        sys.exit(f"cannot bind {addr}")
    server.start()
    log(f"grpc_auth_mock listening on {addr} ({'plaintext' if args.plaintext else 'TLS ' + args.cert}), "
        f"device={args.camera_id}, auth={'OFF' if args.accept_any else 'on'}"
        + (f", inject={args.inject_status}" if args.inject_status else ""))

    done = threading.Event()
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: done.set())
    done.wait()
    server.stop(grace=1)
    with lock:
        log("stats: " + (", ".join(f"{k}={v}" for k, v in sorted(stats.items())) or "(no requests)"))


if __name__ == "__main__":
    main()
