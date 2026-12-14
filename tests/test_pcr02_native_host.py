"""Business callback record checks using synthetic results."""
import json
import subprocess
import tempfile
from pathlib import Path
import unittest
from types import SimpleNamespace
from unittest.mock import patch
from tools.codex_assets import pcr02_native_host as host

from tools.codex_assets.pcr02_native_host import (check_events, check_handoff, check_outbox, check_reconnect,
                                                check_send_stats, native_command, stack_records)


class NativeCallbacks(unittest.TestCase):
    def test_live_matches_delivery_not_acoustic_end(self):
        result = SimpleNamespace(stderr=b"hit_block=1\n")
        with patch.object(host.subprocess, "run", return_value=result), \
                patch.object(host, "check_events", return_value=[2]):
            host.check_live(("adapter",), bytes(2560), [(2, 1)])
            with self.assertRaises(ValueError):
                host.check_live(("adapter",), bytes(2560), [(2, 0)])
            result.stderr = b"hit_block=1\nhit_block=2\n"
            with self.assertRaises(ValueError):
                host.check_live(("adapter",), bytes(2560), [(2, 1)])

    def test_sdk_live_pins_model_and_counts_partial_block(self):
        with patch.object(host.subprocess, "run") as run, \
                patch.object(host, "identity", return_value=("m", "p")), \
                patch.object(host, "observed_delivery", return_value=([2, 1], [640, 650])):
            pairs, _ = host.sdk_control("replay", bytes(1300), None)
            self.assertEqual(pairs, [(2, 0), (1, 1)])
            self.assertEqual(run.call_args[0][0], ["replay", "--live-delivery"])
            with self.assertRaises(ValueError):
                host.sdk_control("replay", bytes(1300), ("m", "other"))

    def test_repeat_pairs_reject_wrong_half_and_shift(self):
        starts = [i*108*640 for i in range(16)]
        before = [s+k*640 for s in starts for k in (54, 89)]
        after = before[1::2]
        host.repeat_positions([2]*32, before, True)
        host.repeat_positions([2]*16, after, False)
        for ids, ends in (([2]*16, before[::2]), ([2]*16, after[:-1]+[after[-1]+640]),
                          ([2]*15+[1], after), ([2]*15, after[:-1]), ([2]*32, before)):
            with self.assertRaises(ValueError):
                host.repeat_positions(ids, ends, False)

    def test_suffix_rejects_false_hit_and_silent_controls(self):
        args = SimpleNamespace(root=None, replay=Path("replay"), native=None, dry_run=False)
        with patch.object(host, "suffix_cases", return_value=[("near_1", 0, 9, b"aa"),
                ("far_6", 2, 4, b"bb"), ("far_9", 1, 5, b"cc")]), patch.object(
                host.subprocess, "run"), patch.object(host, "run_native") as native, patch.object(
                host, "parse_replay") as direct:
            native.return_value = direct.return_value = [1]
            with self.assertRaisesRegex(ValueError, "Unexpected trigger"):
                host.check_suffix(args)
            native.return_value = direct.return_value = []
            with self.assertRaisesRegex(ValueError, "Missing positive"):
                host.check_suffix(args)

    def test_stack_measurements(self):
        line = b"worker_stack=524288 written=18240 entry=4912 fill=165\n"
        second = line.replace(b"165", b"90")
        self.assertEqual(stack_records(line + second, 2)[1]["written"], 18240)
        for bad in (b"", line + second, second, line.replace(b"18240", b"524288"),
                    line.replace(b"18240", b"100"), line.replace(b"4912", b"0"),
                    line.replace(b"4912", b"4912 extra=1")):
            with self.assertRaises(ValueError):
                stack_records(bad, 1)
        with self.assertRaises(ValueError):
            stack_records(line + line, 2)

    def test_outbox(self):
        report = dict(box_bytes=45176, peak=24, refused_full=0, purged=46, failed=2, stale=8, sent=247)
        check_outbox("fixed", 2, 158, report)
        blocked = dict(report, peak=32, refused_full=180, sent=67)
        check_outbox("stalled", 2, 158, blocked)
        for key in blocked:
            with self.assertRaises(ValueError):
                check_outbox("stalled", 2, 158, dict(blocked, **{key: 0}))
        with self.assertRaises(ValueError):
            check_outbox("fixed", 2, 158, dict(report, box_bytes=49153))
        with self.assertRaises(ValueError):
            check_outbox("fixed", 2, 158, blocked)

    def test_chain(self):
        report = dict(cycles=2, queued_old=0, delayed_old=0, invalid_time=0, offline=8, fresh=244)
        check_handoff("integrated", 2, 158, report)
        check_handoff("epoch-only", 2, 158, dict(report, invalid_time=8))
        check_handoff("stamp-only", 2, 158, dict(report, queued_old=48, delayed_old=8))
        check_handoff("handoff", 2, 158, dict(report, queued_old=48, delayed_old=8, invalid_time=8))
        for key in report:
            with self.assertRaises(ValueError):
                check_handoff("integrated", 2, 158, dict(report, **{key: report[key]+1}))

    def test_reconnect(self):
        good = dict(previous=0, offline=4, fresh=122, sent=122)
        check_reconnect("guarded", 158, good)
        check_reconnect("reconnect", 158, dict(good, previous=32, sent=154))
        for change in (dict(previous=1, sent=123), dict(fresh=121), dict(offline=3), dict(sent=121)):
            with self.assertRaises(ValueError):
                check_reconnect("guarded", 158, dict(good, **change))

    def test_send_pressure(self):
        stats = dict(input=202240, capture=202240, forwarded=202240, pending_at_release=28,
                     reclaimed=0, missed=0, refused=0)
        check_send_stats("unlocked", stats)
        check_send_stats("locked", dict(stats, pending_at_release=-1, reclaimed=24, capture=171520))
        limited = dict(stats, pending_at_release=32, refused=4, capture=197120)
        check_send_stats("limited", limited)
        for change in (dict(refused=0), dict(capture=202240), dict(pending_at_release=33),
                       dict(missed=1), dict(reclaimed=1), dict(forwarded=197120)):
            with self.assertRaises(ValueError):
                check_send_stats("limited", dict(limited, **change))
        with self.assertRaises(ValueError):
            check_send_stats("locked", stats)

    def test_host_and_arm_invocations(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            emulator, adapter = root / "qemu", root / "adapter"
            lib = root / "lib"
            lib.mkdir()
            for path in (emulator, adapter, lib / "ld-linux-armhf.so.3", lib / "libzmq.so.5"):
                path.touch()
            self.assertEqual(native_command(adapter), (adapter,))
            self.assertEqual(native_command(adapter, emulator, root, lib),
                             (emulator, "-cpu", "max", "-L", root, "-E",
                              "LD_LIBRARY_PATH=" + str(lib), adapter))
            with self.assertRaises(ValueError):
                native_command(adapter, emulator, root)
            (lib / "libmsc.so.1").touch()
            with self.assertRaises(ValueError):
                native_command(adapter, emulator, root, lib)

    def result(self, key="小窝小窝", slot=0, confidence=-1., posts=1):
        row = dict(rlt=[dict(keyword=key, slot=slot, confidence=confidence)], engine="kws")
        return subprocess.CompletedProcess([], 0, json.dumps(row).encode(),
                                           f"forwarded=1280 hits=1 posts={posts}".encode())

    def test_slots(self):
        self.assertEqual(check_events(self.result(), 1280), [2])
        self.assertEqual(check_events(self.result("你好小窝", 1), 1280), [1])

    def test_fail_closed(self):
        for result in (self.result(slot=1), self.result(slot=False),
                       self.result(confidence=0.5), self.result(posts=0)):
            with self.assertRaises(ValueError):
                check_events(result, 1280)
        with self.assertRaises(ValueError):
            check_events(self.result(), 640)
