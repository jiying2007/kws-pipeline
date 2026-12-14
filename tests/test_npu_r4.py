"""IFORD replay protocol and training perturbation regression."""
import importlib.util
from pathlib import Path
import struct
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/"training")]
from tools.codex_assets import npu_board as board, npu_ctc_r3


class ProtocolTest(unittest.TestCase):
    def test_guarded_app_activity(self):
        from tools.codex_assets.npu_hil_verify import application_activity
        def stat(tick, start=90):
            return "312 (prog_pcr02) S " + "0 "*10 + f"{tick} 2 " + "0 "*6 + str(start)
        log = dict(before=stat(1), during=stat(3), after=stat(8))
        self.assertEqual(application_activity(log, 312), dict(start_ticks=90, app_tick_delta=7))
        for bad in (stat(3), stat(8, 91), stat(8).replace(" S ", " Z "), "missing"):
            with self.assertRaises(ValueError):
                application_activity(dict(log, after=bad), 312)

    def test_live_channel_vs_historical_peak(self):
        from tools.codex_assets.npu_hil_verify import resources
        def sample(t, size, owner):
            return (f"790\n{t} 0\nMemAvailable: 52000 kB\nEnChnNum\n48 2\n"
                    f"DevPassResetCnt\n0 65535 0 0\nuser_pid\n0 308dc0 308dc0 790\n"
                    f"user_pid\n1 {size} 43d80 {owner}\n")
        log = dict(before=sample(10, "b380", 11), during=sample(14, "43d80", 22),
                   after=sample(40, "b380", 33),
                   run="blocks_requested=713 peak_rss_KiB=1420\nreplay_rc=0\n51336 result.bin")
        self.assertEqual(resources(log)["peak_rss_KiB"], 1420)
        for bad in (sample(40, "43d80", 22), sample(40, "b380", 22),
                    sample(40, "b380", 33).replace("790", "791"),
                    sample(40, "b380", 33).replace("65535 0 0", "65535 1 0")):
            with self.assertRaises(ValueError):
                resources(dict(log, after=bad))

    def test_device_capture_binding(self):
        payloads = [b"elf", b"model", b"clean", b"trace"]
        names = ["ctc_replay", "compact.img", "input.bin", "result.bin"]
        lines = [f"{board.sha(data)}  /tmp/kws-r4.abc123/{name}\r\n".encode()
                 for data, name in zip(payloads, names)]
        args = (payloads[0], board.sha(payloads[1]), board.sha(payloads[2]), payloads[3])
        manifest = b"".join(lines)
        self.assertEqual(board.verify_capture(manifest, *args)["manifest"], board.sha(manifest))
        for bad in (manifest + lines[0], manifest.replace(b"abc123", b"def456", 1),
                    manifest.replace(b"input.bin", b"result.bin"), b"".join(reversed(lines))):
            with self.assertRaises(ValueError):
                board.verify_capture(bad, *args)
        for i in range(4):
            wrong = list(args)
            wrong[i] = b"wrong" if i in (0, 3) else board.sha(b"noise")
            with self.assertRaisesRegex(ValueError, "capture mismatch"):
                board.verify_capture(manifest, *wrong)

    def test_simulator_identity_and_event_drift(self):
        clip = dict(pcm="a", label=-1, frames=597, events=[])
        sim = dict(source="offline", variant="white_20dB", blocks=299, input="x",
                   model="m", logits="s", results=[clip])
        trace = dict(sim, source="trace", logits="t", results=[dict(clip, events=[[15, 2]])])
        self.assertEqual(board.compare_trace(trace, sim), dict(logits_equal=False, changed_streams=[0]))
        for key in ("model", "variant", "input", "blocks", "source"):
            with self.assertRaises(ValueError):
                board.compare_trace(trace, dict(sim, **{key: "wrong"}))
        for bad in ([], [dict(clip, label=0)], [dict(clip, frames=598)]):
            with self.assertRaises(ValueError):
                board.compare_trace(trace, dict(sim, results=bad))

    def test_header_and_limits(self):
        block = struct.pack("<I64f", 1, *range(64))
        self.assertEqual(board.encode([block]), b"KWC4\x01\x00\x00\x00" + block)
        for bad in ([], [block[:-1]], [block]*4097):
            with self.assertRaises(ValueError):
                board.encode(bad)


@unittest.skipUnless(all(importlib.util.find_spec(n) for n in ("torch", "numpy")), "optional ML stack")
class ReplayTest(unittest.TestCase):
    def setUp(self):
        import torch
        torch.set_num_threads(1)
        self.clip = dict(label=1, frames=3, pcm="sample")
        self.ref = dict(self.clip, actual=[])

    def test_padded_token_cannot_finish_keyword(self):
        import numpy as np
        logits = (np.eye(5)[1:]*10).reshape(2, 10)
        raw = b"".join(board.RECORD.pack(1, 2, t, 4, *row)
                       for row, t in zip(logits, (40000000, 40000001)))
        out = board.score(raw, [self.clip], [self.ref], "original")
        self.assertEqual(out["logits"], board.sha(logits.astype("<f4").tobytes()))
        self.assertEqual(out["offline_changes"], 0)
        self.assertEqual(out["deadline_misses"], 1)
        self.assertEqual(out["strict_hits"], [0, 0])
        clip = dict(self.clip, frames=4)
        out = board.score(raw, [clip], [dict(clip, actual=[])], "white_20dB")
        self.assertEqual(out["strict_hits"], [1, 0])
        self.assertIsNone(out["offline_changes"])

    def test_bad_trace_or_wrong_reference(self):
        raw = board.RECORD.pack(1, 2, 3, 4, *range(10))
        for bad in (raw, raw*3, raw+board.RECORD.pack(2, 1, 3, 4, *range(10)),
                    raw+board.RECORD.pack(1, 2, 3, 4, *[float("nan")]*10)):
            with self.assertRaises(ValueError):
                board.score(bad, [self.clip], [self.ref], "original")
        with self.assertRaisesRegex(ValueError, "offline clip"):
            board.score(raw*2, [self.clip], [dict(self.ref, pcm="wrong")], "original")

    def test_noise_reproducibility(self):
        import torch
        pcm = torch.arange(1600, dtype=torch.int16).numpy().tobytes()
        rows = [({}, None, pcm, 1, [1, 2, 3, 4])]
        before = torch.random.get_rng_state()
        views = npu_ctc_r3.noise_views(torch, rows, 1)
        self.assertEqual(len(views), 4)
        for a, b in zip(views, npu_ctc_r3.noise_views(torch, rows, 1)):
            self.assertTrue(torch.equal(a, b))
            self.assertTrue(torch.isfinite(a).all())
        self.assertFalse(torch.equal(views[0], views[1]))
        self.assertTrue(torch.equal(before, torch.random.get_rng_state()))
        self.assertEqual(rows[0][2], pcm)
