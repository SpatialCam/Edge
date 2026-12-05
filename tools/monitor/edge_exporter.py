#!/usr/bin/env python3
"""edge_exporter - Prometheus text exporter for a running edge_capture.

It runs beside the pipeline and never talks to it. Sources (all read-only):
  1. the pipeline log file (info level) followed like `tail -F`
  2. `tegrastats` (one child process)
  3. Redis `LLEN <prefix>:outbox` and `LLEN <prefix>:deadletter` on 127.0.0.1
  4. the clip spool directory (file counts and bytes)

Only numbers leave this process. A log line is matched, its numeric fields
are copied into gauges/counters and the line is dropped; track ids, event ids
and profile ids are never stored and never become labels. The only labels are
`camera` (given on the command line) and small fixed sets (stage, kind, type...).

Python 3 standard library only. Listens on 127.0.0.1 only.
"""
import argparse
import glob
import math
import os
import re
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

BIND_HOST = "127.0.0.1"          # fixed on purpose: there is no option to change it
DEFAULT_PORT = 9477
POLL_SEC = 15.0
STALE_SEC = 30.0                 # a source silent this long loses its momentary gauges
MAX_LINE = 64 * 1024             # a longer log line is dropped, not buffered
CAMERA_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")

# name -> (type, help)
METRICS = {
    "edge_exporter_up": ("gauge", "1 while the exporter runs"),
    "edge_exporter_errors_total": ("counter", "Unexpected errors inside the exporter by source (log, poll, tegrastats)"),
    "edge_exporter_thread_alive": ("gauge", "1 while the exporter thread of that name runs"),
    "edge_log_found": ("gauge", "1 when a pipeline log file is being followed"),
    "edge_log_last_line_age_seconds": ("gauge", "Seconds since the exporter last read a pipeline log line"),
    "edge_process_start_time_seconds": ("gauge", "Unix time of the pipeline start seen in the log (counters restart from 0 then)"),
    "edge_log_lines_total": ("counter", "Pipeline log lines of level warning and error only; counted by the exporter"),
    "edge_yolo_fps": ("gauge", "Detector frames per second averaged since the pipeline started (not a recent rate; "
                               "use rate(edge_frames_inferred_total{stage=\"yolo\"}[1m]) for that)"),
    "edge_frames_inferred_total": ("counter", "Frames inferred per stage"),
    "edge_frames_dropped_total": ("counter", "Frames dropped before inference per stage"),
    "edge_queue_depth": ("gauge", "Queue depth by queue"),
    "edge_queue_dropped_total": ("counter", "Items dropped from a queue"),
    "edge_join_joined_total": ("counter", "Detector/depth frame pairs joined"),
    "edge_join_miss_total": ("counter", "Frames with no depth partner"),
    "edge_join_stale_total": ("counter", "Frames joined with a stale partner"),
    "edge_join_best_diff_seconds": ("gauge", "Timestamp difference of the last joined pair"),
    "edge_reid_calls_total": ("counter", "Re-ID calls by result"),
    "edge_reid_latency_seconds": ("gauge", "Re-ID latency since start (mean, max)"),
    "edge_encoder_bitrate_bps": ("gauge", "Clip encoder bitrate over the last report"),
    "edge_encoder_gop_seconds": ("gauge", "Clip encoder keyframe interval"),
    "edge_events_total": ("counter", "Events produced by type; counted by the exporter"),
    "edge_fall_rejected_total": ("counter", "Fall candidates rejected as too fast; counted by the exporter"),
    "edge_clips_total": ("counter", "Clips by kind and state"),
    "edge_clip_mux_max_seconds": ("gauge", "Longest clip packaging time since start"),
    "edge_spool_pending": ("gauge", "Clips waiting in the spool as the pipeline reports"),
    "edge_spool_pending_bytes": ("gauge", "Bytes waiting in the spool as the pipeline reports"),
    "edge_spool_dead": ("gauge", "Clips in the spool dead-letter as the pipeline reports"),
    "edge_spool_evicted_total": ("counter", "Clips evicted from a full spool"),
    "edge_spool_dir_files": ("gauge", "Header files found in the spool directory"),
    "edge_spool_dir_bytes": ("gauge", "Bytes found in the spool directory"),
    "edge_upload_total": ("counter", "Clip upload attempts by kind and result"),
    "edge_upload_bytes_total": ("counter", "Clip bytes uploaded"),
    "edge_upload_last_lag_seconds": ("gauge", "Event time to upload ack of the last event clip"),
    "edge_stay_runs_total": ("counter", "Stay recording runs"),
    "edge_stay_runs_open": ("gauge", "Stay recording runs open now"),
    "edge_stay_segments_total": ("counter", "Stay recording segments by end (all, run_end, interrupted)"),
    "edge_stay_init_changed_total": ("counter", "Stay segments whose fMP4 init changed inside a run"),
    "edge_event_sent_total": ("counter", "Events acknowledged by the server"),
    "edge_event_store_pending": ("gauge", "Events pending as the pipeline reports"),
    "edge_event_rpc_latency_seconds": ("gauge", "Event RPC latency (p50, p95, max)"),
    "edge_event_failures_total": ("counter", "Event send failures by kind (from the end-of-run totals line)"),
    "edge_event_server_unavailable": ("gauge", "1 after a server-unavailable line until the server is reachable again"),
    "edge_event_outbox_depth": ("gauge", "Redis outbox list length"),
    "edge_event_deadletter_depth": ("gauge", "Redis dead-letter list length"),
    "edge_redis_up": ("gauge", "1 when the last Redis LLEN succeeded"),
    "jetson_tegrastats_up": ("gauge", "1 while tegrastats lines arrive"),
    "jetson_cpu_utilization_ratio": ("gauge", "CPU utilisation per core (0..1)"),
    "jetson_gpu_utilization_ratio": ("gauge", "GPU utilisation (0..1)"),
    "jetson_ram_used_bytes": ("gauge", "System RAM in use"),
    "jetson_ram_total_bytes": ("gauge", "System RAM total"),
    "jetson_swap_used_bytes": ("gauge", "Swap in use"),
    "jetson_temperature_celsius": ("gauge", "Temperature by zone"),
    "jetson_power_watts": ("gauge", "Power by rail"),
}

EVENT_TYPES = {
    "Fall": "fall",
    "Loitering STARTED": "loitering_started",
    "Loitering ENDED": "loitering_ended",
    "Transit SETTLED": "transit_settled",
    "Transit EXITED": "transit_exited",
    "UnknownDetected": "unknown_detected",
}
MAX_CORES = 12
TEMP_ZONES = {"cpu", "gpu", "soc0", "soc1", "soc2", "tj"}
POWER_RAILS = {"VDD_IN", "VDD_CPU_GPU_CV", "VDD_SOC"}

# gauges that describe "right now" and must not outlive their source
LOG_MOMENTARY = ("edge_yolo_fps", "edge_queue_depth")
REDIS_DEPTHS = ("edge_event_outbox_depth", "edge_event_deadletter_depth")


class Registry:
    """Thread-safe store of (metric name, fixed labels) -> number."""

    def __init__(self, camera):
        self._lock = threading.Lock()
        self._v = {}
        self._camera = camera

    def set(self, name, value, **labels):
        assert name in METRICS, name
        value = float(value)
        if not math.isfinite(value):
            return
        with self._lock:
            self._v[(name, tuple(sorted(labels.items())))] = value

    def inc(self, name, **labels):
        assert name in METRICS, name
        key = (name, tuple(sorted(labels.items())))
        with self._lock:
            self._v[key] = self._v.get(key, 0.0) + 1.0

    def get(self, name, **labels):
        with self._lock:
            return self._v.get((name, tuple(sorted(labels.items()))))

    def drop(self, pred):
        """Remove every series whose metric name satisfies pred."""
        with self._lock:
            for k in [k for k in self._v if pred(k[0])]:
                del self._v[k]

    def render(self):
        with self._lock:
            items = sorted(self._v.items())
        out, last = [], None
        for (name, labels), value in items:
            if name != last:
                mtype, mhelp = METRICS[name]
                out.append("# HELP %s %s" % (name, mhelp.replace("\\", "\\\\")))
                out.append("# TYPE %s %s" % (name, mtype))
                last = name
            lab = [("camera", self._camera)] + list(labels)
            text = ",".join('%s="%s"' % (k, str(v).replace("\\", "\\\\").replace('"', '\\"')) for k, v in lab)
            out.append("%s{%s} %s" % (name, text, repr(value) if value != int(value) else str(int(value))))
        return "\n".join(out) + "\n"


# ---------------------------------------------------------------- log lines

_NUM = r"\d+(?:\.\d+)?"
_LINE = re.compile(r"^\[(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)\.(\d{3})\] \[(\w+)\] \[t\d+\] (.*)$")
_KV = re.compile(r"\b([a-z_0-9]+)=(-?" + _NUM + ")")
_YOLO = re.compile(r"^yolo: inferred=")
_DEPTH = re.compile(r"^depth: inferred=")
_JOIN = re.compile(r"^orchestrator: joined=")
_REID = re.compile(r"^(?:orchestrator|totals): reid calls=.*?mean=(" + _NUM + r")ms, max=(" + _NUM + r")ms")
_ENC = re.compile(r"^clip: (\d+) kbps, .*?gop=(" + _NUM + r")s")
_CLIP = re.compile(r"^(?:clip pipeline|totals): clip requested=")
_STAY = re.compile(
    r"^(?:clip pipeline|totals): clip stay runs=(\d+) \(open=(\d+)\), segments=(\d+) "
    r"\(run_end=(\d+), interrupted=(\d+)\)")
_SPOOL = re.compile(r"spool pending=(\d+) \((" + _NUM + r") MB, memory=\d+, dead=(\d+), evicted=(\d+)")
_UPLOADED = re.compile(
    r"uploaded=(\d+) \((" + _NUM + r") MB\), transient=(\d+), unsupported=(\d+), unauthorized=(\d+), dead=(\d+)")
_PACKAGED = re.compile(r"packaged=(\d+) \(([^)]*)\), mux max=(\d+)ms")
_EVENT = re.compile(r"^event: (Fall|Loitering STARTED|Loitering ENDED|Transit SETTLED|Transit EXITED|UnknownDetected) ")
_SENT = re.compile(r"^transmit: sent=(\d+), store_pending=(\d+).*?rpc p50=(" + _NUM + r")ms p95=(" + _NUM +
                   r")ms max=(" + _NUM + r")ms")
_TOTALS_TX = re.compile(r"^transmit: totals accepted=")
_BEST_DIFF = re.compile(r"best_diff=(-?\d+)ms")
_LAST_LAG = re.compile(r"last_lag=(" + _NUM + r")s")
_INIT_CHANGED = re.compile(r"init_changed=(\d+)")


def _kv(text):
    return {k: float(v) for k, v in _KV.findall(text)}


def parse_line(line, reg):
    """Copy the numeric fields of one pipeline log line into `reg`.

    Returns True when the line had the pipeline's line shape. Nothing of the
    line is kept: no text, no ids. A line that cannot be read as numbers is
    counted in edge_exporter_errors_total{source="log"} and skipped.
    """
    if "] [debug] " in line[:40]:
        return True
    m = _LINE.match(line)
    if not m:
        return False
    try:
        _apply(m.group(1), m.group(3), m.group(4), reg)
    except (ValueError, OverflowError, KeyError, IndexError, AttributeError):
        reg.inc("edge_exporter_errors_total", source="log")
    return True


def _apply(stamp, level, msg, reg):
    if level in ("warning", "error", "critical"):
        reg.inc("edge_log_lines_total", level="error" if level == "critical" else level)

    if msg.startswith("logger initialized"):
        _pipeline_restarted(reg, stamp)
    elif _YOLO.match(msg):
        kv = _kv(msg)
        reg.set("edge_yolo_fps", kv.get("fps", 0))
        reg.set("edge_frames_inferred_total", kv.get("inferred", 0), stage="yolo")
        reg.set("edge_frames_dropped_total", kv.get("drop_yolo_frame", 0), stage="yolo")
        reg.set("edge_queue_depth", kv.get("yolo_frame_q", 0), queue="yolo_frame")
        reg.set("edge_queue_depth", kv.get("yolo_q", 0), queue="yolo_out")
        reg.set("edge_queue_dropped_total", kv.get("drop_yolo_q", 0), queue="yolo_out")
    elif _DEPTH.match(msg):
        kv = _kv(msg)
        reg.set("edge_frames_inferred_total", kv.get("inferred", 0), stage="depth")
        reg.set("edge_frames_dropped_total", kv.get("drop_depth_frame", 0), stage="depth")
        reg.set("edge_queue_depth", kv.get("depth_frame_q", 0), queue="depth_frame")
        reg.set("edge_queue_depth", kv.get("depth_q", 0), queue="depth_out")
    elif _JOIN.match(msg):
        kv = _kv(msg)
        reg.set("edge_join_joined_total", kv.get("joined", 0))
        reg.set("edge_join_miss_total", kv.get("miss", 0))
        reg.set("edge_join_stale_total", kv.get("stale", 0))
        reg.set("edge_queue_depth", kv.get("detection_q", 0), queue="detection")
        d = _BEST_DIFF.search(msg)
        if d:
            reg.set("edge_join_best_diff_seconds", int(d.group(1)) / 1000.0)
    elif _REID.match(msg):
        r = _REID.match(msg)
        kv = _kv(msg)
        reg.set("edge_reid_calls_total", kv.get("ok", 0), result="ok")
        reg.set("edge_reid_calls_total", kv.get("failed", 0), result="failed")
        reg.set("edge_reid_latency_seconds", float(r.group(1)) / 1000.0, stat="mean")
        reg.set("edge_reid_latency_seconds", float(r.group(2)) / 1000.0, stat="max")
    elif _ENC.match(msg):
        r = _ENC.match(msg)
        reg.set("edge_encoder_bitrate_bps", int(r.group(1)) * 1000)
        reg.set("edge_encoder_gop_seconds", float(r.group(2)))
    elif _CLIP.match(msg):
        _clip_line(msg, reg)
    elif _STAY.match(msg):
        _stay_line(msg, reg)
    elif _EVENT.match(msg):
        reg.inc("edge_events_total", type=EVENT_TYPES[_EVENT.match(msg).group(1)])
    elif msg.startswith("graph: Fall rejected "):
        reg.inc("edge_fall_rejected_total")
    elif msg.startswith("transmit: server unavailable") or msg.startswith("transmit: server unreachable"):
        reg.set("edge_event_server_unavailable", 1)
    elif msg.startswith("transmit: server reachable again"):
        reg.set("edge_event_server_unavailable", 0)
    elif _SENT.match(msg):
        r = _SENT.match(msg)
        reg.set("edge_event_sent_total", int(r.group(1)))
        reg.set("edge_event_store_pending", int(r.group(2)))
        reg.set("edge_event_server_unavailable", 0)
        for stat, g in (("p50", 3), ("p95", 4), ("max", 5)):
            reg.set("edge_event_rpc_latency_seconds", float(r.group(g)) / 1000.0, stat=stat)
    elif _TOTALS_TX.match(msg):
        kv = _kv(msg)
        reg.set("edge_event_sent_total", kv.get("sent", 0))
        reg.set("edge_event_store_pending", kv.get("store_pending", 0))
        for kind in ("transient_failures", "auth_failures", "dead_lettered", "rejected_dropped",
                     "memory_dropped", "encode_failed"):
            reg.set("edge_event_failures_total", kv.get(kind, 0), kind=kind)


_KEPT_OVER_RESTART = frozenset((
    "edge_exporter_up", "edge_exporter_errors_total", "edge_exporter_thread_alive", "edge_log_found",
    "edge_log_lines_total", "edge_events_total", "edge_fall_rejected_total", "edge_event_outbox_depth",
    "edge_event_deadletter_depth", "edge_redis_up", "edge_spool_dir_files", "edge_spool_dir_bytes"))


def _pipeline_restarted(reg, stamp):
    # Values copied from the log restart from 0 with the pipeline; drop the old
    # ones so a stale number is not served. Exporter-counted counters stay.
    reg.drop(lambda n: n.startswith("edge_") and n not in _KEPT_OVER_RESTART)
    reg.set("edge_event_server_unavailable", 0)
    reg.set("edge_process_start_time_seconds", time.mktime(time.strptime(stamp, "%Y-%m-%d %H:%M:%S")))


def _spool_and_upload(msg, reg, kind):
    s = _SPOOL.search(msg)
    if s:
        reg.set("edge_spool_pending", int(s.group(1)), kind=kind)
        reg.set("edge_spool_pending_bytes", float(s.group(2)) * 1e6, kind=kind)
        reg.set("edge_spool_dead", int(s.group(3)), kind=kind)
        reg.set("edge_spool_evicted_total", int(s.group(4)), kind=kind)
    u = _UPLOADED.search(msg)
    if u:
        reg.set("edge_upload_total", int(u.group(1)), kind=kind, result="ok")
        reg.set("edge_upload_bytes_total", float(u.group(2)) * 1e6, kind=kind)
        for i, result in enumerate(("transient", "unsupported", "unauthorized", "dead"), start=3):
            reg.set("edge_upload_total", int(u.group(i)), kind=kind, result=result)
    p = _PACKAGED.search(msg)
    if p:
        reg.set("edge_clips_total", int(p.group(1)), kind=kind, state="packaged")
        reg.set("edge_clip_mux_max_seconds", int(p.group(3)) / 1000.0, kind=kind)
        inner = _kv(p.group(2))
        for state in ("verify_failed", "mux_failed", "queue_dropped"):
            if state in inner:
                reg.set("edge_clips_total", inner[state], kind=kind, state=state)


def _clip_line(msg, reg):
    head = msg.split("|", 1)[0]
    kv = _kv(head)
    for state in ("requested", "completed", "truncated", "no_data", "busy", "merged"):
        if state in kv:
            reg.set("edge_clips_total", kv[state], kind="event", state=state)
    _spool_and_upload(msg, reg, "event")
    lag = _LAST_LAG.search(msg)
    if lag:
        reg.set("edge_upload_last_lag_seconds", float(lag.group(1)))


def _stay_line(msg, reg):
    r = _STAY.match(msg)
    reg.set("edge_stay_runs_total", int(r.group(1)))
    reg.set("edge_stay_runs_open", int(r.group(2)))
    reg.set("edge_stay_segments_total", int(r.group(3)), end="all")
    reg.set("edge_stay_segments_total", int(r.group(4)), end="run_end")
    reg.set("edge_stay_segments_total", int(r.group(5)), end="interrupted")
    ic = _INIT_CHANGED.search(msg)
    if ic:
        reg.set("edge_stay_init_changed_total", int(ic.group(1)))
    _spool_and_upload(msg, reg, "stay")


# ---------------------------------------------------------------- tegrastats

_RAM = re.compile(r"\bRAM (\d+)/(\d+)MB")
_SWAP = re.compile(r"\bSWAP (\d+)/(\d+)MB")
_CPU = re.compile(r"\bCPU \[([^\]]*)\]")
_GPU = re.compile(r"\bGR3D_FREQ (\d+)%")
_TEMP = re.compile(r"\b([A-Za-z0-9_]+)@(-?" + _NUM + r")C\b")
_POWER = re.compile(r"\b(VDD_[A-Z0-9_]+) (\d+)mW/(\d+)mW")
_CORE = re.compile(r"\s*(\d+)%")


def parse_tegrastats(line, reg):
    m = _RAM.search(line)
    if not m:
        return False
    reg.set("jetson_ram_used_bytes", int(m.group(1)) * 1048576)
    reg.set("jetson_ram_total_bytes", int(m.group(2)) * 1048576)
    m = _SWAP.search(line)
    if m:
        reg.set("jetson_swap_used_bytes", int(m.group(1)) * 1048576)
    m = _CPU.search(line)
    if m:
        for i, part in enumerate(m.group(1).split(",")[:MAX_CORES]):
            p = _CORE.match(part)
            if p:                                   # "off" cores are skipped
                reg.set("jetson_cpu_utilization_ratio", int(p.group(1)) / 100.0, core=str(i))
    m = _GPU.search(line)
    if m:
        reg.set("jetson_gpu_utilization_ratio", int(m.group(1)) / 100.0)
    for zone, value in _TEMP.findall(line):
        if zone in TEMP_ZONES:
            reg.set("jetson_temperature_celsius", float(value), zone=zone)
    for rail, now_mw, _avg in _POWER.findall(line):
        if rail in POWER_RAILS:
            reg.set("jetson_power_watts", int(now_mw) / 1000.0, rail=rail)
    return True


# ---------------------------------------------------------------- collectors

def resolve_log(path):
    """A file path as it is, or the newest *.log of a directory. None when there is none."""
    if not os.path.isdir(path):
        return path
    best, best_m = None, -1.0
    for f in glob.glob(os.path.join(path, "*.log")):
        try:
            mt = os.path.getmtime(f)
        except OSError:                             # gone between glob and stat
            continue
        if mt > best_m:
            best, best_m = f, mt
    return best


class LogFollower(threading.Thread):
    """Follows one log file in binary mode. step() does one bounded piece of work."""

    RECHECK_SEC = 5.0
    CHUNK = 65536

    def __init__(self, path, reg, from_end=False):
        super().__init__(daemon=True, name="log")
        self.path, self.reg, self.from_end = path, reg, from_end
        self.last_read = None                       # wall time a line was last read
        self._fh = None
        self._current = self._inode = None
        self._pos = 0                               # file offset just after the last complete line
        self._buf = b""
        self._skip = False                          # dropping an over-long or half-seen line
        self._offsets = {}                          # (path, inode) -> offset, so a file is not read twice
        self._opened_once = False
        self._checked = None

    def _close(self, forget):
        if self._fh:
            try:
                self._fh.close()
            except OSError:
                pass
        if self._current is not None:
            key = (self._current, self._inode)
            if forget:
                self._offsets.pop(key, None)
            else:
                self._offsets[key] = self._pos
                while len(self._offsets) > 16:
                    self._offsets.pop(next(iter(self._offsets)))
        self._fh = None
        self._current = self._inode = None
        self._buf, self._skip = b"", False

    def _recheck(self):
        target = resolve_log(self.path)
        try:
            st = os.stat(target) if target else None
        except OSError:
            st = None
        if st is None:
            self._close(forget=True)                # gone: a new file of the same inode starts at 0
        elif self._fh is None or target != self._current or st.st_ino != self._inode or st.st_size < self._pos:
            truncated = (self._fh is not None and target == self._current and st.st_ino == self._inode)
            self._close(forget=truncated)
            try:
                fh = open(target, "rb")
            except OSError:
                fh = None
            if fh is not None:
                start = self._offsets.get((target, st.st_ino), 0)
                if start > st.st_size:
                    start = 0
                if self.from_end and not self._opened_once:
                    start = st.st_size
                    if start > 0:                   # do not parse the tail of a line we did not see the head of
                        fh.seek(start - 1)
                        self._skip = fh.read(1) != b"\n"
                fh.seek(start)
                self._fh, self._current, self._inode, self._pos = fh, target, st.st_ino, start
                self._opened_once = True
        self.reg.set("edge_log_found", 1 if self._fh else 0)

    def step(self, now=None):
        """Re-check the file when due, then read one chunk. True when bytes were read."""
        now = time.monotonic() if now is None else now
        if self._fh is None or self._checked is None or now - self._checked >= self.RECHECK_SEC:
            self._checked = now
            self._recheck()
        if self._fh is None:
            return False
        chunk = self._fh.read(self.CHUNK)
        if not chunk:
            return False
        data = self._buf + chunk
        lines = data.split(b"\n")
        self._buf = lines.pop()                     # the part after the last newline, maybe empty
        for raw in lines:
            self._pos += len(raw) + 1
            if self._skip:
                self._skip = False
                continue
            if len(raw) > MAX_LINE:
                continue
            if parse_line(raw.decode("utf-8", "replace") + "\n", self.reg):
                self.last_read = time.time()
        if len(self._buf) > MAX_LINE:               # a line with no end in sight: drop it as it comes
            self._pos += len(self._buf)
            self._buf, self._skip = b"", True
        return True

    def run(self):
        while True:
            try:
                busy = self.step()
            except Exception:                       # never let the follower die silently
                self.reg.inc("edge_exporter_errors_total", source="log")
                self._close(forget=False)
                busy = False
            if not busy:
                time.sleep(0.5)


class Tegrastats(threading.Thread):
    def __init__(self, reg, interval_ms):
        super().__init__(daemon=True, name="tegrastats")
        self.reg, self.interval_ms = reg, interval_ms
        self.last = 0.0

    def run(self):
        while True:
            proc = None
            try:
                proc = subprocess.Popen(["tegrastats", "--interval", str(self.interval_ms)],
                                        stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                        text=True, errors="replace")
                for line in proc.stdout:
                    try:
                        if parse_tegrastats(line[:4096], self.reg):
                            self.last = time.time()
                    except (ValueError, OverflowError):
                        self.reg.inc("edge_exporter_errors_total", source="tegrastats")
            except OSError:                         # no tegrastats on this machine
                time.sleep(55)
            except Exception:
                self.reg.inc("edge_exporter_errors_total", source="tegrastats")
            finally:
                if proc is not None:
                    try:
                        proc.kill()
                        proc.wait(timeout=5)
                    except Exception:
                        pass
            time.sleep(5)


def redis_llen(key, port, timeout=1.0):
    """LLEN over a plain socket to 127.0.0.1. The only command this exporter sends."""
    k = key.encode()
    req = b"*2\r\n$4\r\nLLEN\r\n$" + str(len(k)).encode() + b"\r\n" + k + b"\r\n"
    with socket.create_connection((BIND_HOST, port), timeout=timeout) as s:
        s.sendall(req)
        data = b""
        while not data.endswith(b"\r\n") and len(data) < 64:
            chunk = s.recv(64)
            if not chunk:
                break
            data += chunk
    if not data.startswith(b":"):
        raise ValueError("unexpected Redis reply")
    return int(data[1:].strip())


def scan_spool(root):
    """{(kind, state): (header files, bytes)} for the four spool directories."""
    out = {}
    for kind, sub in (("event", ""), ("stay", "stay")):
        for state in ("pending", "dead"):
            d = os.path.join(root, sub, state)
            files = size = 0
            try:
                with os.scandir(d) as it:
                    for e in it:
                        try:                        # a file may vanish while we look at it
                            if e.is_file(follow_symlinks=False):
                                size += e.stat(follow_symlinks=False).st_size
                                files += e.name.endswith(".hdr")
                        except OSError:
                            continue
            except OSError:
                pass
            out[(kind, state)] = (files, size)
    return out


def drop_stale(reg, follower, tegra, now=None):
    """Remove momentary gauges whose source has gone quiet, so an old value is not served as current."""
    now = time.time() if now is None else now
    if follower is not None and (follower.last_read is None or now - follower.last_read > STALE_SEC):
        reg.drop(lambda n: n in LOG_MOMENTARY)
    if tegra is not None:
        up = now - tegra.last < STALE_SEC
        reg.set("jetson_tegrastats_up", 1 if up else 0)
        if not up:
            reg.drop(lambda n: n.startswith("jetson_") and n != "jetson_tegrastats_up")


class Poller(threading.Thread):
    def __init__(self, reg, redis_prefix, redis_port, spool, tegra, follower):
        super().__init__(daemon=True, name="poll")
        self.reg, self.prefix, self.port, self.spool = reg, redis_prefix, redis_port, spool
        self.tegra, self.follower = tegra, follower

    def once(self):
        if self.prefix:
            try:
                outbox = redis_llen(self.prefix + ":outbox", self.port)
                dead = redis_llen(self.prefix + ":deadletter", self.port)
            except (OSError, ValueError):
                self.reg.set("edge_redis_up", 0)
                self.reg.drop(lambda n: n in REDIS_DEPTHS)
            else:
                self.reg.set("edge_event_outbox_depth", outbox)
                self.reg.set("edge_event_deadletter_depth", dead)
                self.reg.set("edge_redis_up", 1)
        if self.spool:
            for (kind, state), (files, size) in scan_spool(self.spool).items():
                self.reg.set("edge_spool_dir_files", files, kind=kind, state=state)
                self.reg.set("edge_spool_dir_bytes", size, kind=kind, state=state)
        drop_stale(self.reg, self.follower, self.tegra)

    def run(self):
        while True:
            try:
                self.once()
            except Exception:
                self.reg.inc("edge_exporter_errors_total", source="poll")
            time.sleep(POLL_SEC)


def make_handler(reg, follower, tegra, threads):
    class Handler(BaseHTTPRequestHandler):
        timeout = 5                                 # a client that stalls cannot hold a thread

        def do_GET(self):
            if self.path.split("?")[0] != "/metrics":
                self.send_error(404)
                return
            for t in threads:
                reg.set("edge_exporter_thread_alive", 1 if t.is_alive() else 0, thread=t.name)
            drop_stale(reg, follower, tegra)
            if follower is not None and follower.last_read:
                reg.set("edge_log_last_line_age_seconds", max(0.0, time.time() - follower.last_read))
            body = reg.render().encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; version=0.0.4; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass
    return Handler


def camera_label(value):
    if not CAMERA_RE.match(value):
        raise argparse.ArgumentTypeError("camera label must match [A-Za-z0-9_.-]{1,64}")
    return value


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--log", required=True,
                    help="pipeline log file, or a directory holding one live *.log (the newest is followed)")
    ap.add_argument("--camera", required=True, type=camera_label, help="value of the camera label")
    ap.add_argument("--port", type=int, default=DEFAULT_PORT, help="port on 127.0.0.1 (default %d)" % DEFAULT_PORT)
    ap.add_argument("--spool", help="CLIP_SPOOL_DIR of the pipeline (optional)")
    ap.add_argument("--redis-prefix", help="event store key prefix, e.g. edge:<CAMERA_ID> (optional)")
    ap.add_argument("--redis-port", type=int, default=6379)
    ap.add_argument("--from-end", action="store_true", help="skip what the first log file already holds")
    ap.add_argument("--no-tegrastats", action="store_true")
    ap.add_argument("--tegrastats-interval-ms", type=int, default=5000)
    a = ap.parse_args()

    reg = Registry(a.camera)
    reg.set("edge_exporter_up", 1)
    follower = LogFollower(a.log, reg, a.from_end)
    tegra = None if a.no_tegrastats else Tegrastats(reg, a.tegrastats_interval_ms)
    poller = Poller(reg, a.redis_prefix, a.redis_port, a.spool, tegra, follower)
    threads = [t for t in (follower, tegra, poller) if t is not None]
    for t in threads:
        t.start()
    ThreadingHTTPServer((BIND_HOST, a.port), make_handler(reg, follower, tegra, threads)).serve_forever()


if __name__ == "__main__":
    main()
