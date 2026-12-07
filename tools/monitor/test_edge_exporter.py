#!/usr/bin/env python3
"""Parser checks for edge_exporter. Run: python3 tools/monitor/test_edge_exporter.py

The input lines written in this file are synthetic: the shape is the pipeline's,
the numbers and ids are made up. testdata/sample_info.txt holds statistic lines of
two real runs with the ids removed. If a log format changes in src/, change the
lines here with it.
"""
import os
import sys
import tempfile
import time
import unittest

sys.dont_write_bytecode = True

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import edge_exporter as ex  # noqa: E402

P = "[2026-01-02 03:04:05.678] [info] [t111] "
W = "[2026-01-02 03:04:05.678] [warning] [t111] "
E = "[2026-01-02 03:04:05.678] [error] [t111] "
D = "[2026-01-02 03:04:05.678] [debug] [t111] "


def feed(lines, reg=None):
    reg = reg or ex.Registry("cam-test")
    for line in lines:
        ex.parse_line(line + "\n", reg)
    return reg


class LogLines(unittest.TestCase):
    def test_yolo_depth_join(self):
        r = feed([
            P + "yolo: inferred=600, fps=29.94, yolo_frame_q=2, drop_yolo_frame=3, yolo_q=1, drop_yolo_q=4",
            P + "depth: inferred=610, depth_frame_q=1, drop_depth_frame=5, depth_q=2",
            P + "orchestrator: joined=590, miss=7, stale=1, best_diff=33ms, yolo_q=0, depth_q=0, detection_q=6",
        ])
        self.assertEqual(r.get("edge_yolo_fps"), 29.94)
        self.assertEqual(r.get("edge_frames_inferred_total", stage="yolo"), 600)
        self.assertEqual(r.get("edge_frames_dropped_total", stage="yolo"), 3)
        self.assertEqual(r.get("edge_queue_depth", queue="yolo_frame"), 2)
        self.assertEqual(r.get("edge_queue_dropped_total", queue="yolo_out"), 4)
        self.assertEqual(r.get("edge_frames_inferred_total", stage="depth"), 610)
        self.assertEqual(r.get("edge_frames_dropped_total", stage="depth"), 5)
        self.assertEqual(r.get("edge_join_joined_total"), 590)
        self.assertEqual(r.get("edge_join_miss_total"), 7)
        self.assertEqual(r.get("edge_join_stale_total"), 1)
        self.assertEqual(r.get("edge_join_best_diff_seconds"), 0.033)
        self.assertEqual(r.get("edge_queue_depth", queue="detection"), 6)

    def test_join_line_with_same_frame_keys(self):
        # JOIN_WAIT_MS builds append keys after detection_q; the fields read here keep their place and meaning
        r = feed([
            P + "orchestrator: joined=900, miss=2, stale=0, best_diff=0ms, yolo_q=0, depth_q=1, detection_q=3, "
                "dt=0ms, dframe=0, exact=880, older=15, newer=5, waited=870, wait_timeout=4, "
                "wait_mean=4.2ms, wait_max=31.0ms",
            P + "orchestrator: joined=930, miss=2, stale=1, best_diff=33ms, yolo_q=0, depth_q=0, detection_q=2, "
                "dt=-33ms, dframe=-1, exact=909, older=16, newer=5, waited=899, wait_timeout=5, "
                "wait_mean=4.3ms, wait_max=50.0ms",
        ])
        self.assertEqual(r.get("edge_join_joined_total"), 930)
        self.assertEqual(r.get("edge_join_miss_total"), 2)
        self.assertEqual(r.get("edge_join_stale_total"), 1)
        self.assertEqual(r.get("edge_join_best_diff_seconds"), 0.033)
        self.assertEqual(r.get("edge_queue_depth", queue="detection"), 2)
        self.assertIsNone(r.get("edge_exporter_errors_total", source="log"))

    def test_reid_and_encoder(self):
        r = feed([
            P + "orchestrator: reid calls=41, ok=40, failed=1, completed=13, mean=3.85ms, max=6.41ms, "
                "max_in_frame=1, enabled=true | identity known=0, seen_before=9, new_unknown=4, "
                "overlap_skipped=0, observe_skipped=3",
            P + "clip: 1195 kbps, 30.0 pkt/s, avg 4.9 KB/pkt, gop=1.00s, keyframes=15, age frame=0.2ms packet=-81.9ms",
        ])
        self.assertEqual(r.get("edge_reid_calls_total", result="ok"), 40)
        self.assertEqual(r.get("edge_reid_calls_total", result="failed"), 1)
        self.assertAlmostEqual(r.get("edge_reid_latency_seconds", stat="mean"), 0.00385)
        self.assertAlmostEqual(r.get("edge_reid_latency_seconds", stat="max"), 0.00641)
        self.assertEqual(r.get("edge_encoder_bitrate_bps"), 1195000)
        self.assertEqual(r.get("edge_encoder_gop_seconds"), 1.0)

    def test_clip_pipeline(self):
        r = feed([
            P + "clip pipeline: clip requested=6, completed=5, truncated=1, no_data=0, busy=2, open=1, merged=3, "
                "dup=0, ring=27.9s/4081 KB | packaged=5 (raw=0, verify_failed=1), mux max=21ms | spool pending=4 "
                "(8.8 MB, memory=0, dead=2, evicted=1, disk=ok) | uploaded=9 (12.5 MB), transient=12, "
                "unsupported=1, unauthorized=2, dead=3, last_lag=1.25s",
        ])
        for state, want in (("requested", 6), ("completed", 5), ("truncated", 1), ("no_data", 0), ("busy", 2),
                            ("merged", 3), ("packaged", 5), ("verify_failed", 1)):
            self.assertEqual(r.get("edge_clips_total", kind="event", state=state), want, state)
        self.assertEqual(r.get("edge_spool_pending", kind="event"), 4)
        self.assertEqual(r.get("edge_spool_pending_bytes", kind="event"), 8.8e6)
        self.assertEqual(r.get("edge_spool_dead", kind="event"), 2)
        self.assertEqual(r.get("edge_spool_evicted_total", kind="event"), 1)
        self.assertEqual(r.get("edge_upload_total", kind="event", result="ok"), 9)
        self.assertEqual(r.get("edge_upload_total", kind="event", result="transient"), 12)
        self.assertEqual(r.get("edge_upload_total", kind="event", result="unsupported"), 1)
        self.assertEqual(r.get("edge_upload_total", kind="event", result="unauthorized"), 2)
        self.assertEqual(r.get("edge_upload_total", kind="event", result="dead"), 3)
        self.assertEqual(r.get("edge_upload_bytes_total", kind="event"), 12.5e6)
        self.assertEqual(r.get("edge_upload_last_lag_seconds"), 1.25)
        self.assertEqual(r.get("edge_clip_mux_max_seconds", kind="event"), 0.021)

    def test_clip_stay(self):
        r = feed([
            P + "clip pipeline: clip stay runs=4 (open=1), segments=17 (run_end=3, interrupted=2), stays covered=6 "
                "(open=0, capped=0, not covered=0), ended covered=6 / own clip=0, ids dropped=0 | packaged=17 "
                "(21.1 MB, mux_failed=1, verify_failed=2, queue_dropped=3), mux max=17ms | spool pending=7 "
                "(9.5 MB, memory=0, dead=1, evicted=0, disk=ok) | uploaded=10 (11.6 MB), transient=31, "
                "unsupported=0, unauthorized=0, dead=0 | init_changed=5",
        ])
        self.assertEqual(r.get("edge_stay_runs_total"), 4)
        self.assertEqual(r.get("edge_stay_runs_open"), 1)
        self.assertEqual(r.get("edge_stay_segments_total", end="all"), 17)
        self.assertEqual(r.get("edge_stay_segments_total", end="run_end"), 3)
        self.assertEqual(r.get("edge_stay_segments_total", end="interrupted"), 2)
        self.assertEqual(r.get("edge_stay_init_changed_total"), 5)
        self.assertEqual(r.get("edge_clips_total", kind="stay", state="packaged"), 17)
        self.assertEqual(r.get("edge_clips_total", kind="stay", state="mux_failed"), 1)
        self.assertEqual(r.get("edge_clips_total", kind="stay", state="verify_failed"), 2)
        self.assertEqual(r.get("edge_clips_total", kind="stay", state="queue_dropped"), 3)
        self.assertEqual(r.get("edge_spool_pending", kind="stay"), 7)
        self.assertEqual(r.get("edge_upload_total", kind="stay", result="ok"), 10)
        self.assertEqual(r.get("edge_upload_total", kind="stay", result="transient"), 31)
        # the event clip numbers are not touched by a stay line
        self.assertIsNone(r.get("edge_clips_total", kind="event", state="requested"))

    def test_totals_lines_use_the_same_fields(self):
        r = feed([
            P + "totals: clip requested=2, completed=2, truncated=0, no_data=0, busy=0, open=0, merged=1, "
                "ring=24.1s/652 KB | packaged=2 (raw=0, verify_failed=0), mux max=9ms | spool pending=0 "
                "(0.0 MB, memory=0, dead=0, evicted=0, disk=ok) | uploaded=2 (1.0 MB), transient=0, "
                "unsupported=0, unauthorized=0, dead=0, last_lag=0.40s",
            P + "totals: clip stay runs=1 (open=0), segments=3 (run_end=1, interrupted=0), stays covered=1 "
                "(open=0, capped=0, not covered=0), ended covered=1 / own clip=0, ids dropped=0 | packaged=3 "
                "(4.0 MB, mux_failed=0, verify_failed=0, queue_dropped=0), mux max=8ms | spool pending=0 "
                "(0.0 MB, memory=0, dead=0, evicted=0, disk=ok) | uploaded=3 (4.0 MB), transient=0, "
                "unsupported=0, unauthorized=0, dead=0 | init_changed=0",
            P + "totals: reid calls=5, ok=5, failed=0, completed=2, mean=4.00ms, max=7.00ms, max_in_frame=1, "
                "enabled=true | identity known=0, seen_before=1, new_unknown=1, overlap_skipped=0, observe_skipped=0",
        ])
        self.assertEqual(r.get("edge_clips_total", kind="event", state="merged"), 1)
        self.assertEqual(r.get("edge_stay_segments_total", end="all"), 3)
        self.assertEqual(r.get("edge_reid_calls_total", result="ok"), 5)

    def test_events_are_counted_without_ids(self):
        r = feed([
            P + "event: Fall trk=40 identity=unknown event time 2.00s before judged",
            P + "event: Loitering STARTED trk=6 identity=unknown event time 3.50s before judged",
            P + "event: Loitering STARTED trk=7 identity=known event time 3.50s before judged",
            P + "event: Loitering ENDED trk=6 identity=unknown event time 0.00s before judged",
            P + "event: Transit SETTLED trk=34 identity=unresolved event time 1.80s before judged",
            P + "event: Transit EXITED trk=34 identity=unknown event time 0.97s before judged",
            P + "event: UnknownDetected trk=6 identity=unknown event time 3.90s before judged",
            P + "event: SomethingNew trk=1 identity=unknown event time 0.00s before judged",
            P + "graph: Fall rejected trk=21 transition=0.07s < 0.15s aspect 1.55 -> 0.73 descent=0.072 "
                "box=964x703+60+2 of 1280x720 edges=T upright=2/29",
        ])
        self.assertEqual(r.get("edge_events_total", type="fall"), 1)
        self.assertEqual(r.get("edge_events_total", type="loitering_started"), 2)
        self.assertEqual(r.get("edge_events_total", type="loitering_ended"), 1)
        self.assertEqual(r.get("edge_events_total", type="transit_settled"), 1)
        self.assertEqual(r.get("edge_events_total", type="transit_exited"), 1)
        self.assertEqual(r.get("edge_events_total", type="unknown_detected"), 1)
        self.assertEqual(r.get("edge_fall_rejected_total"), 1)
        values = "\n".join(x for x in r.render().split("\n") if not x.startswith("#"))
        for leak in ("trk", "identity", "34", "SomethingNew", "known"):
            self.assertNotIn(leak, values.replace("unknown_detected", ""), leak)

    def test_transmit(self):
        r = feed([
            W + "transmit: server unavailable (grpc 14: failed to connect to all addresses) -> keeping events, "
                "retry with backoff 200..10000ms",
        ])
        self.assertEqual(r.get("edge_event_server_unavailable"), 1)
        self.assertEqual(r.get("edge_log_lines_total", level="warning"), 1)
        feed([P + "transmit: server reachable again -> draining (store_pending=3, memory=0)"], r)
        self.assertEqual(r.get("edge_event_server_unavailable"), 0)
        feed([E + "transmit: server unreachable for 60s (last: grpc 14), store_pending=3, memory=0 -> keeping"], r)
        self.assertEqual(r.get("edge_event_server_unavailable"), 1)
        self.assertEqual(r.get("edge_log_lines_total", level="error"), 1)
        feed([P + "transmit: sent=20, store_pending=2, memory=0, event_q=0, drop_event_q=0, rpc p50=14.0ms "
                  "p95=112.6ms max=197.4ms (last 20)"], r)
        self.assertEqual(r.get("edge_event_sent_total"), 20)
        self.assertEqual(r.get("edge_event_store_pending"), 2)
        self.assertEqual(r.get("edge_event_server_unavailable"), 0)
        self.assertAlmostEqual(r.get("edge_event_rpc_latency_seconds", stat="p95"), 0.1126)
        feed([P + "transmit: totals accepted=27, sent=25, transient_failures=23, auth_failures=1, dead_lettered=2, "
                  "rejected_dropped=0, memory_dropped=0, encode_failed=0, big_record_discarded=0, store_pending=0"], r)
        self.assertEqual(r.get("edge_event_sent_total"), 25)
        self.assertEqual(r.get("edge_event_failures_total", kind="transient_failures"), 23)
        self.assertEqual(r.get("edge_event_failures_total", kind="dead_lettered"), 2)

    def test_debug_and_foreign_lines(self):
        r = ex.Registry("cam-test")
        self.assertTrue(ex.parse_line(D + "yolo: inferred=999, fps=1.00, yolo_frame_q=0, drop_yolo_frame=0\n", r))
        self.assertIsNone(r.get("edge_yolo_fps"))
        self.assertFalse(ex.parse_line("T0=2026-01-02T03:04:05 file=x head=abc\n", r))
        self.assertFalse(ex.parse_line("\n", r))
        self.assertTrue(ex.parse_line(P + "something the exporter does not know\n", r))
        self.assertEqual(r.render(), "\n")

    def test_restart_drops_copied_values_and_keeps_own_counters(self):
        r = feed([
            P + "yolo: inferred=600, fps=29.94, yolo_frame_q=0, drop_yolo_frame=3, yolo_q=1, drop_yolo_q=0",
            P + "event: Fall trk=1 identity=unknown event time 2.00s before judged",
            W + "transmit: server unavailable (grpc 14) -> keeping events, retry with backoff 200..10000ms",
            P + "logger initialized (level=info)",
        ])
        self.assertIsNone(r.get("edge_frames_inferred_total", stage="yolo"))
        self.assertEqual(r.get("edge_events_total", type="fall"), 1)
        self.assertEqual(r.get("edge_log_lines_total", level="warning"), 1)
        self.assertEqual(r.get("edge_event_server_unavailable"), 0)
        self.assertGreater(r.get("edge_process_start_time_seconds"), 1.7e9)


class Tegra(unittest.TestCase):
    LINE = ("01-02-2026 03:04:05 RAM 3246/7620MB (lfb 53x4MB) SWAP 10/3810MB (cached 0MB) "
            "CPU [2%@1728,100%@1728,off,37%@1728] GR3D_FREQ 65% cpu@52.937C soc2@50.562C gpu@52.468C "
            "tj@52.937C other@99C VDD_IN 8358mW/8300mW VDD_CPU_GPU_CV 3198mW/3100mW VDD_SOC 1621mW/1600mW "
            "VDD_NEW 5mW/5mW")

    def test_fields_and_fixed_label_sets(self):
        r = ex.Registry("cam-test")
        self.assertTrue(ex.parse_tegrastats(self.LINE, r))
        self.assertEqual(r.get("jetson_ram_used_bytes"), 3246 * 1048576)
        self.assertEqual(r.get("jetson_ram_total_bytes"), 7620 * 1048576)
        self.assertEqual(r.get("jetson_swap_used_bytes"), 10 * 1048576)
        self.assertEqual(r.get("jetson_cpu_utilization_ratio", core="0"), 0.02)
        self.assertEqual(r.get("jetson_cpu_utilization_ratio", core="1"), 1.0)
        self.assertIsNone(r.get("jetson_cpu_utilization_ratio", core="2"))       # off
        self.assertEqual(r.get("jetson_cpu_utilization_ratio", core="3"), 0.37)
        self.assertEqual(r.get("jetson_gpu_utilization_ratio"), 0.65)
        self.assertEqual(r.get("jetson_temperature_celsius", zone="tj"), 52.937)
        self.assertIsNone(r.get("jetson_temperature_celsius", zone="other"))     # not in the allow list
        self.assertEqual(r.get("jetson_power_watts", rail="VDD_IN"), 8.358)
        self.assertIsNone(r.get("jetson_power_watts", rail="VDD_NEW"))

    def test_not_a_tegrastats_line(self):
        self.assertFalse(ex.parse_tegrastats("hello", ex.Registry("cam-test")))


class Output(unittest.TestCase):
    def test_render(self):
        r = ex.Registry('cam"x')
        r.set("edge_yolo_fps", 29.5)
        r.set("edge_frames_inferred_total", 10, stage="yolo")
        r.set("edge_frames_inferred_total", 12, stage="depth")
        text = r.render()
        self.assertIn("# TYPE edge_yolo_fps gauge\n", text)
        self.assertIn('edge_yolo_fps{camera="cam\\"x"} 29.5\n', text)
        self.assertEqual(text.count("# TYPE edge_frames_inferred_total counter"), 1)
        self.assertIn('edge_frames_inferred_total{camera="cam\\"x",stage="depth"} 12\n', text)

    def test_every_metric_set_by_the_parsers_is_declared(self):
        with self.assertRaises(AssertionError):
            ex.Registry("c").set("edge_not_declared", 1)

    def test_bind_host_is_loopback(self):
        self.assertEqual(ex.BIND_HOST, "127.0.0.1")


class Spool(unittest.TestCase):
    def test_scan(self):
        with tempfile.TemporaryDirectory() as root:
            for sub in ("pending", "dead", "stay/pending", "stay/dead"):
                os.makedirs(os.path.join(root, sub))
            for name, size in (("a.hdr", 10), ("a.mp4", 1000), ("b.hdr", 10), ("b.mp4", 500)):
                with open(os.path.join(root, "pending", name), "wb") as f:
                    f.write(b"x" * size)
            with open(os.path.join(root, "stay/pending", "s.hdr"), "wb") as f:
                f.write(b"x" * 7)
            got = ex.scan_spool(root)
            self.assertEqual(got[("event", "pending")], (2, 1520))
            self.assertEqual(got[("event", "dead")], (0, 0))
            self.assertEqual(got[("stay", "pending")], (1, 7))
            self.assertEqual(ex.scan_spool(os.path.join(root, "missing"))[("stay", "dead")], (0, 0))

    def test_newest_log_of_a_directory(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(ex.resolve_log(d))
            for i, name in enumerate(("old.log", "new.log", "note.txt")):
                p = os.path.join(d, name)
                open(p, "w").close()
                os.utime(p, (1000 + i, 1000 + i))
            self.assertEqual(ex.resolve_log(d), os.path.join(d, "new.log"))
            self.assertEqual(ex.resolve_log("/x/y.log"), "/x/y.log")


class BadInput(unittest.TestCase):
    def test_malformed_numbers_do_not_raise(self):
        r = ex.Registry("cam-test")
        for msg in (
            "orchestrator: reid calls=1, ok=1, failed=0, completed=1, mean=1.2.3ms, max=4.00ms, max_in_frame=1",
            "clip: 1195 kbps, 30.0 pkt/s, avg 4.9 KB/pkt, gop=.s, keyframes=15",
            "clip: 99999999999999999999999999 kbps, 30.0 pkt/s, gop=1.00s",
            "yolo: inferred=, fps=, yolo_frame_q=",
            "transmit: sent=1, store_pending=0, memory=0, event_q=0, drop_event_q=0, rpc p50=..ms p95=1ms max=1ms",
            "clip pipeline: clip stay runs=4 (open=1), segments=17 (run_end=3, interrupted=2) | packaged=1 (), mux max=1ms",
            "clip pipeline: clip requested=1 | spool pending=1 (. MB, memory=0, dead=0, evicted=0, disk=ok)",
            "logger initialized (level=info)",
        ):
            self.assertTrue(ex.parse_line(P + msg + "\n", r), msg)
        self.assertTrue(ex.parse_line("[9999-99-99 99:99:99.999] [info] [t1] logger initialized\n", r))
        self.assertEqual(r.get("edge_exporter_errors_total", source="log"), 1)      # the impossible date
        self.assertIsNone(r.get("edge_reid_latency_seconds", stat="mean"))

    def test_non_finite_values_are_not_stored(self):
        r = ex.Registry("cam-test")
        for v in (float("nan"), float("inf"), float("-inf")):
            r.set("edge_yolo_fps", v)
        self.assertIsNone(r.get("edge_yolo_fps"))
        r.set("edge_yolo_fps", 1e400 if False else 30)
        self.assertEqual(r.get("edge_yolo_fps"), 30)

    def test_camera_label_is_checked(self):
        self.assertEqual(ex.camera_label("cam-dev_1.a"), "cam-dev_1.a")
        for bad in ("", "a b", 'a"b', "a\nb", "x" * 65, "카메라"):
            with self.assertRaises(Exception):
                ex.camera_label(bad)


class Fixture(unittest.TestCase):
    """Statistic lines of two real runs (ids removed) give the totals those runs reported."""

    def test_real_lines(self):
        r = ex.Registry("cam-test")
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "testdata", "sample_info.txt")
        shaped = 0
        with open(path) as f:
            for line in f:
                shaped += ex.parse_line(line, r)
        self.assertEqual(shaped, 181)                                   # all but the two comment lines
        self.assertIsNone(r.get("edge_exporter_errors_total", source="log"))
        got = {t: r.get("edge_events_total", type=t) for t in ex.EVENT_TYPES.values()}
        self.assertEqual(got, {"fall": 3, "loitering_started": 9, "loitering_ended": 9, "transit_settled": 6,
                               "transit_exited": 7, "unknown_detected": 7})            # 14 + 27 events
        self.assertEqual(r.get("edge_fall_rejected_total"), 1)
        # the second run's own numbers (copied values restart with the pipeline)
        self.assertEqual(r.get("edge_clips_total", kind="event", state="requested"), 16)
        self.assertEqual(r.get("edge_clips_total", kind="event", state="merged"), 0)
        self.assertEqual(r.get("edge_stay_segments_total", end="all"), 17)
        self.assertEqual(r.get("edge_stay_segments_total", end="run_end"), 4)
        self.assertEqual(r.get("edge_event_server_unavailable"), 1)
        self.assertEqual(r.get("edge_log_lines_total", level="warning"), 1)


class Follow(unittest.TestCase):
    Y = P + "yolo: inferred=%d, fps=29.00, yolo_frame_q=0, drop_yolo_frame=0, yolo_q=0, drop_yolo_q=0\n"
    F = P + "event: Fall trk=1 identity=unknown event time 2.00s before judged\n"

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = self.tmp.name
        self.t = 0.0
        self.made = []

    def tearDown(self):
        for f in self.made:
            f._close(forget=False)
        self.tmp.cleanup()

    def drain(self, f, recheck=True):
        if recheck:
            self.t += 10                             # past RECHECK_SEC
        while f.step(self.t):
            pass

    def write(self, name, data, mode="ab"):
        with open(os.path.join(self.d, name), mode) as fh:
            fh.write(data if isinstance(data, bytes) else data.encode())

    def follower(self, name="a.log", **kw):
        r = ex.Registry("cam-test")
        f = ex.LogFollower(os.path.join(self.d, name) if name else self.d, r, **kw)
        self.made.append(f)
        return f, r

    def falls(self, r):
        return r.get("edge_events_total", type="fall")

    def test_missing_then_created_then_appended(self):
        f, r = self.follower()
        self.drain(f)
        self.assertEqual(r.get("edge_log_found"), 0)
        self.write("a.log", self.F)
        self.drain(f)
        self.assertEqual((r.get("edge_log_found"), self.falls(r)), (1, 1))
        self.write("a.log", self.F + self.F)
        self.drain(f, recheck=False)
        self.assertEqual(self.falls(r), 3)
        self.assertIsNotNone(f.last_read)

    def test_partial_line_waits_for_its_end(self):
        f, r = self.follower()
        self.write("a.log", self.F[:30])
        self.drain(f)
        self.assertIsNone(self.falls(r))
        self.write("a.log", self.F[30:])
        self.drain(f)
        self.assertEqual(self.falls(r), 1)

    def test_multibyte_split_anywhere(self):
        line = (W + "graph: 가림 이어받음 — 한글과 긴 줄표가 든 줄\n").encode() + self.F.encode()
        for cut in range(1, len(line)):
            f, r = self.follower("m%d.log" % cut)
            self.write("m%d.log" % cut, line[:cut])
            self.drain(f)
            self.write("m%d.log" % cut, line[cut:])
            self.drain(f)
            self.assertEqual((self.falls(r), r.get("edge_log_lines_total", level="warning")), (1, 1), cut)
            self.assertIsNone(r.get("edge_exporter_errors_total", source="log"))

    def test_invalid_bytes_and_long_lines(self):
        f, r = self.follower()
        self.write("a.log", b"\xff\xfe\x00garbage\n" + b"x" * (ex.MAX_LINE * 3) + b"\n" + self.F.encode())
        self.drain(f)
        self.assertEqual(self.falls(r), 1)
        self.write("a.log", b"y" * (ex.MAX_LINE + 10))           # no newline yet
        self.drain(f)
        self.write("a.log", (" tail\n" + self.F).encode())
        self.drain(f)
        self.assertEqual(self.falls(r), 2)
        self.assertLess(len(f._buf), ex.MAX_LINE + 1)

    def test_truncate_restarts_from_the_top(self):
        f, r = self.follower()
        self.write("a.log", self.F * 3)
        self.drain(f)
        self.write("a.log", self.F, mode="wb")
        self.drain(f)
        self.assertEqual(self.falls(r), 4)

    def test_rotation_by_rename(self):
        f, r = self.follower()
        self.write("a.log", self.F)
        self.drain(f)
        os.rename(os.path.join(self.d, "a.log"), os.path.join(self.d, "a.log.1"))
        self.write("a.log", self.F + self.F)
        self.drain(f)
        self.assertEqual(self.falls(r), 3)

    def test_gone_then_back_is_read_again_even_with_the_same_inode(self):
        f, r = self.follower()
        self.write("a.log", self.F * 2)
        self.drain(f)
        os.unlink(os.path.join(self.d, "a.log"))
        self.drain(f)
        self.assertEqual(r.get("edge_log_found"), 0)
        self.write("a.log", self.F * 3)                       # often the same inode number again
        self.drain(f)
        self.assertEqual((r.get("edge_log_found"), self.falls(r)), (1, 5))

    def test_from_end_skips_old_lines_and_a_half_seen_line(self):
        self.write("a.log", self.F * 4 + self.F[:20])
        f, r = self.follower(from_end=True)
        self.drain(f)
        self.write("a.log", self.F[20:] + self.F)
        self.drain(f)
        self.assertEqual(self.falls(r), 1)
        # only the first file is skipped: a later new file is read from its top
        os.unlink(os.path.join(self.d, "a.log"))
        self.drain(f)
        self.write("a.log", self.F * 2)
        self.drain(f)
        self.assertEqual(self.falls(r), 3)

    def test_two_files_flipping_are_not_counted_twice(self):
        f, r = self.follower(name=None)
        now = time.time()
        for i in range(5):
            for j, name in enumerate(("a.log", "b.log")):
                self.write(name, self.F)
                os.utime(os.path.join(self.d, name), (now + 10 * i + j, now + 10 * i + j))
                self.drain(f)
        # b.log is the newest after every pair; a.log's later lines are never the newest file's, and no line twice
        self.assertLessEqual(self.falls(r), 10)
        self.assertGreaterEqual(self.falls(r), 5)
        before = self.falls(r)
        for _ in range(4):
            for name in ("a.log", "b.log"):
                os.utime(os.path.join(self.d, name))
                self.drain(f)
        self.assertEqual(self.falls(r), 10)                   # everything read exactly once by now
        self.assertGreaterEqual(10, before)

    def test_directory_file_vanishing_is_not_an_error(self):
        f, r = self.follower(name=None)
        self.write("a.log", self.F)
        self.drain(f)
        os.unlink(os.path.join(self.d, "a.log"))
        self.drain(f)
        self.assertEqual((r.get("edge_log_found"), self.falls(r)), (0, 1))
        self.assertIsNone(r.get("edge_exporter_errors_total", source="log"))


class Stale(unittest.TestCase):
    class Src:
        last_read = None
        last = 0.0

    def test_momentary_gauges_leave_with_their_source(self):
        r = ex.Registry("cam-test")
        log, teg = self.Src(), self.Src()
        now = 1000.0
        log.last_read, teg.last = now, now
        r.set("edge_yolo_fps", 29)
        r.set("edge_queue_depth", 1, queue="detection")
        r.set("edge_frames_inferred_total", 5, stage="yolo")
        r.set("jetson_gpu_utilization_ratio", 0.5)
        ex.drop_stale(r, log, teg, now + 10)
        self.assertEqual((r.get("edge_yolo_fps"), r.get("jetson_gpu_utilization_ratio")), (29, 0.5))
        self.assertEqual(r.get("jetson_tegrastats_up"), 1)
        ex.drop_stale(r, log, teg, now + ex.STALE_SEC + 1)
        self.assertIsNone(r.get("edge_yolo_fps"))
        self.assertIsNone(r.get("edge_queue_depth", queue="detection"))
        self.assertIsNone(r.get("jetson_gpu_utilization_ratio"))
        self.assertEqual(r.get("jetson_tegrastats_up"), 0)
        self.assertEqual(r.get("edge_frames_inferred_total", stage="yolo"), 5)     # counters stay

    def test_redis_down_removes_the_depths(self):
        r = ex.Registry("cam-test")
        r.set("edge_event_outbox_depth", 7)
        r.set("edge_event_deadletter_depth", 1)
        p = ex.Poller(r, "edge:none", 1, None, None, None)       # port 1: nothing listens
        p.once()
        self.assertEqual(r.get("edge_redis_up"), 0)
        self.assertIsNone(r.get("edge_event_outbox_depth"))
        self.assertIsNone(r.get("edge_event_deadletter_depth"))

    def test_handler_has_a_timeout(self):
        h = ex.make_handler(ex.Registry("c"), None, None, [])
        self.assertEqual(h.timeout, 5)


if __name__ == "__main__":
    unittest.main()
