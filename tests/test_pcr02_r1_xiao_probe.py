from hashlib import sha256
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_xiao_probe as probe


class XiaoProbe(unittest.TestCase):
    def test_repeated_stalls_require_recovery_between_callbacks(self):
        stops = (45, 133, 264, 341, 428, 559)
        events = b"".join(b'{"end_sample":%d}\n' % ((s+5)*640) for s in stops)
        rows = [f"burst seq={s} depth=18 resume_ns=0 hit_seq={s+4} delay_ns=570000000 "
                f"caught_seq={s+20} catch_ns=95000000\n" for s in stops]
        def check(lines):
            return probe.check_bursts([s.encode() for s in lines], 18, events,
                                      dict(high=18, max_event_ns=570000000))
        self.assertEqual(len(check(rows)), 6)
        self.assertEqual(check(rows)[0]["earliest_ns"], 560000000)
        self.assertEqual(check(rows)[0]["excess_ns"], 10000000)
        with self.assertRaises(ValueError):
            check(rows[:-1])
        for key, value in (("hit_seq=49", "hit_seq=50"), ("depth=18", "depth=17"),
                           ("caught_seq=65", "caught_seq=133"), ("catch_ns=95000000", "catch_ns=-1"),
                           ("delay_ns=570000000", "delay_ns=1000"), ("resume_ns=0", "resume_ns=30000000")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                check([rows[0].replace(key, value), *rows[1:]])

    def test_overflow_requires_reset_and_segment_projection_counts(self):
        marker = ("XIAO_PROBE_SUPPORT 3\nXIAO_PROBE_KEEP_WO 1\n"
                  f"XIAO_PROBE {probe.fit.XIAO_SHA} 764\n").encode()
        proc = probe.subprocess.CompletedProcess([], 3, b"", marker)
        events = b"event\n"*5
        record = events + (
            "paced frames=590 consumed=574 dropped=16 resets=1 high=16 events=5 producer_late=0 "
            "slow=0 completion_late=2 max_jitter_ns=0 max_wait_ns=720000000 max_feed_ns=10 "
            "max_thread_ns=10 max_finish_ns=720000010 max_event_ns=5 elapsed_ns=23600000010 "
            "cpu_ns=6000 peak_rss_kib=1000\n"
            f"paced_metrics model={probe.fit.MODEL} pack={probe.fit.PACK} "
            "feed_cpu_ns=5000 cpu_over=0 feed_over=0 queue_over=2 jitter_over=0\n"
            "stall cap=16 seq=133 count=18 ring_bytes=20864\nresult=3\n").encode()
        self.assertEqual(probe.check_paced(proc, record, 16, 18, events)["exit"], 3)
        info = dict(cap=16, wait=18, markers=marker.decode(), exit=3,
                    program_sha256=sha256(b"exe").hexdigest(), pcm_sha256=sha256(b"pcm").hexdigest(),
                    record_sha256=sha256(record).hexdigest())
        def verify(meta):
            return probe.verify_board(meta, record, {"arm16": info["program_sha256"]}, b"pcm", b"full", events)
        self.assertEqual(verify(info)["stats"]["dropped"], 16)
        for key, bad_value in (("cap", True), ("wait", 0), ("exit", 0), ("markers", ""),
                               ("pcm_sha256", "x"), ("record_sha256", "x"), ("program_sha256", "x")):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify({**info, key: bad_value})
        for bad in (record.replace(b"resets=1", b"resets=0"), record.replace(b"result=3", b"result=0"),
                    record.replace(b"count=18", b"count=10"), record.replace(b"event\n", b"other\n")):
            with self.assertRaises(ValueError):
                probe.check_paced(proc, bad, 16, 18, events)
        proc.stderr = marker.replace(b" 764", b" 786")
        with self.assertRaises(ValueError):
            probe.check_paced(proc, record, 16, 18, events)

    def test_support_requires_distinct_marker_and_both_stream_recoveries(self):
        row = f"XIAO_PROBE {probe.fit.XIAO_SHA} 2\n".encode()
        guarded = b"XIAO_PROBE_KEEP_WO 1\n"+row
        supported = b"XIAO_PROBE_SUPPORT 3\n"+guarded
        probe.check_marker(supported, 1200, True, "support3")
        for data, mode in [(guarded, "support3"), (supported, True), (supported, False)]:
            with self.assertRaises(ValueError):
                probe.check_marker(data, 1200, True, mode)
        self.assertEqual(probe.joined_expected("joined", False, "support3"), [(1, 172160), (1, 360960)])
        base = probe.joined_expected("joined", True, True)
        after = probe.joined_expected("joined", True, "support3")
        self.assertEqual([e for e in after if e not in base], [(2, 88320), (1, 221440)])
        self.assertEqual(probe.joined_expected("reset_4", True, True), [])

    def test_soak_validates_negative_and_mixed_runs(self):
        clips = {"a": bytes(1280), "b": bytes(1280)}
        def run(exe, data, targets, *, feed_only, validate_run):
            self.assertTrue(feed_only)
            frames = (len(data)//2-720)//480+1
            marker = f"XIAO_PROBE_KEEP_WO 1\nXIAO_PROBE {probe.fit.XIAO_SHA} {frames}\n"
            proc = probe.subprocess.CompletedProcess([], 0, b"", marker.encode() if exe == "v2" else b"")
            validate_run(proc, len(data)//2)
            return dict(callbacks=[(1, 1280)])
        paths = dict(root=Path("."), ffmpeg="ff", baseline="v", host="v2")
        digest = lambda n: sha256(bytes(n)).hexdigest()
        with patch.object(probe.fit.soak, "load", return_value=({"s": list(clips)}, clips)), \
                patch.object(probe.fit.soak, "development_clips", return_value=[(1, bytes(1280))]), \
                patch.object(probe.fit.nb, "CLEAN", {"negative": digest(2560), "mixed": digest(3840)}), \
                patch.object(probe.fit.band, "NEGATIVE", {"linear": digest(2560)}), \
                patch.object(probe.fit.band, "EXPECTED", {"linear": digest(3840)}), \
                patch.object(probe.fit.nb, "narrowband", side_effect=lambda f, d, l: d), \
                patch.object(probe.fit.band, "identity", return_value=(probe.fit.MODEL, probe.fit.PACK)), \
                patch.object(probe.fit.soak, "run", side_effect=run):
            report = probe.long_pair(paths, True, 2)
            self.assertEqual(report["negative_raw"]["host"]["extra_delivery"], [(1, 1280)])
            self.assertEqual(report["mixed_linear"]["host"]["delivered"], {0: 1280})
            with self.assertRaisesRegex(ValueError, "identity or frame count"):
                probe.long_pair(paths, False, 1)

    def test_stream_keeps_negative_context_and_scores_deliveries(self):
        clips = [(1, b"ab"*640), (0, b"cd"*640), (2, b"ef"*640)]
        whole = b"".join(d+bytes(16000) for _, d in clips)
        def fake(cmd, pcm, candidate, keep_wo):
            self.assertTrue(keep_wo)
            self.assertEqual(pcm, whole)
            return b"", [(1, 640), (1, 9600), (2, 17920)]
        with patch.object(probe.fit.soak, "development_clips", return_value=clips), \
                patch.object(probe.fit.nb, "narrowband", side_effect=lambda f, d, l: d), \
                patch.object(probe, "replay", side_effect=fake) as replay:
            result = probe.continuous(dict(root=Path("."), ffmpeg="ff", baseline="v", host="v2"), True)
        self.assertEqual(replay.call_count, 6)
        for row in result.values():
            self.assertEqual(row["host"], ({0: 640, 1: 17920}, [(1, 9600)]))

    def test_sweep_pairs_offsets_and_preserves_extra_events(self):
        clips = [(1, b"ab"*640), (0, b"cd"*640)]
        def fake(cmd, pcm, candidate, keep_wo):
            start = (len(pcm)-16000)//2-640
            self.assertEqual(cmd, ["v2" if candidate else "v"])
            self.assertIn(start, range(9600, 10080, 40))
            if pcm[2*start:2*start+2] == b"cd":
                return b"", [(2, 10240)] if candidate else []
            return b"", [(1, 10240)] if candidate == (start != 9600) else []
        with patch.object(probe.fit.soak, "development_clips", return_value=clips), \
                patch.object(probe.fit.nb, "narrowband", side_effect=lambda f, d, l: d), \
                patch.object(probe, "replay", side_effect=fake) as replay:
            result = probe.sweep(dict(root=Path("."), ffmpeg="ff", baseline="v", host="v2"))
        self.assertEqual(replay.call_count, 144)
        self.assertEqual(set(result), {"raw", "linear", "alaw"})
        for rows in result.values():
            summary = probe.summarize(rows)
            self.assertEqual(summary[0]["candidate"]["extras"], 12)
            self.assertEqual(summary[1]["gains"], 11)
            self.assertEqual(summary[1]["losses"], 1)
            self.assertEqual(summary[1]["candidate"]["variable"], 1)

    def test_synthetic_controls_do_not_mix_in_background(self):
        clips = [(1, b"ab"*640)]*70
        with patch.object(probe.fit.soak, "development_clips", return_value=clips), \
                patch.object(probe.fit.nb, "narrowband", return_value=b"cd"*640), \
                patch.object(probe.fit.pause, "cases", return_value=[((0, 1, 0, 358), b"ef", b"gh")]):
            rows = list(probe.synthetic(Path("."), "unused"))
        self.assertEqual(len(rows), 13)
        for name, audio, target in rows[:-1]:
            pad = int(name.split("_")[-1])*16
            self.assertEqual(target, (1, pad, pad+640))
            self.assertEqual(audio, bytes(2*pad)+b"cd"*640+bytes(16000))
        self.assertEqual(rows[-1], ("near_358", b"ef", None))

    def test_identity_and_frame_count_are_both_required(self):
        row = f"XIAO_PROBE {probe.fit.XIAO_SHA} 2\n".encode()
        probe.check_marker(row, 1200, True)
        guarded = b"XIAO_PROBE_KEEP_WO 1\n"+row
        probe.check_marker(guarded, 1200, True, True)
        with self.assertRaises(ValueError):
            probe.check_marker(guarded, 1200, True)
        with self.assertRaises(ValueError):
            probe.check_marker(row, 1200, True, True)
        probe.check_marker(b"", 1200, False)
        for data in (b"", row+row, row.replace(b" 2", b" 1"), row.replace(b"03d", b"03c")):
            with self.assertRaises(ValueError):
                probe.check_marker(data, 1200, True)
        with self.assertRaises(ValueError):
            probe.check_marker(row, 1200, False)
        with self.assertRaises(ValueError):
            probe.check_marker(row, 1199, True)

    def test_export_refuses_other_residual_and_existing_file(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/"row"
            with self.assertRaises(ValueError):
                probe.fit.export_xiao(path, b"bad")
            self.assertFalse(path.exists())
            data = bytes(2256)
            with patch.object(probe.fit, "XIAO_SHA", sha256(data).hexdigest()):
                probe.fit.export_xiao(path, data)
                self.assertEqual(path.stat().st_mode & 0o077, 0)
                with self.assertRaises(FileExistsError):
                    probe.fit.export_xiao(path, data)
                self.assertEqual(path.read_bytes(), data)
