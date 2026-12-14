"""Synthetic stream boundaries and callback protocol, no vendor runtime."""
import io
import json
from contextlib import redirect_stdout
from subprocess import CompletedProcess
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_field_pair as field
from tools.codex_assets import pcr02_r1_soak as soak


def result(word=1, end=1200, trace=b"R1_BOUNDS 1 0 1", samples=1281):
    line = json.dumps(dict(keyword_id=word, slot=2-word, end_sample=end)).encode()
    return CompletedProcess([], 0, line, trace + f"\nbytes={samples*2} events=1 ".encode())


class Soak(unittest.TestCase):
    def test_callback_shifts_use_targets_not_event_position(self):
        targets = [(1, 0, 640), (2, 6400, 7680), (1, 12800, 14080)]
        changes = soak.callback_changes([(1, 640), (2, 7680)], [(2, 7040), (1, 13440)], targets, 16000)
        self.assertEqual(changes, dict(gained=[2], lost=[0], extras_equal=True,
                                      shifts=[dict(index=1, word=2, before=7680, after=7040, delta_ms=-40)]))
        self.assertFalse(soak.callback_changes([], [(1, 640)], [], 640)["extras_equal"])

    def test_reviewed_delivery(self):
        reviews = [("g", 2, 1, b"ab", "accepted"), ("g", 3, 2, b"ab", "rejected")]
        labels = soak.probe_reviews([(2, b"ab"), (1, b"ab")], reviews)
        report = soak.delivery_report([(1, 7680)], [(2, 0, 1280), (1, 6400, 7040)], 8000, labels)
        self.assertEqual(report["reviews"]["K2/rejected"], dict(total=1, matched=0))
        self.assertEqual(report["reviews"]["K1/accepted"], dict(total=1, matched=1))
        self.assertEqual(report["missed"], [0])
        self.assertEqual(report["latest_from_clip_end_ms"], 40)
        self.assertIsNone(soak.delivery_report([], [], 1024)["latest_from_clip_end_ms"])
        with self.assertRaises(ValueError):
            soak.probe_reviews([(1, b"xx")], reviews)
        with self.assertRaises(ValueError):
            soak.probe_reviews([(1, b"ab")], reviews + [("g", 4, 1, b"ab", "rejected")])
        with self.assertRaises(ValueError):
            soak.delivery_report([], [], 1024, labels)

    def test_paired_callback_windows(self):
        targets = [(1, 640, 1600), (2, 6400, 7680), (1, 12800, 14080), (2, 19200, 21120)]
        r1 = [(1, 640), (2, 1280), (1, 6400), (1, 6400), (2, 7040)]
        vendor = [(1, 5760), (1, 13440)]
        row = soak.paired_callbacks(r1, vendor, targets, 23040)
        self.assertEqual(row["r1_extra"], [(1, 640), (2, 1280), (1, 6400)])
        self.assertEqual(row["by_word"][1], dict(both=1, neither=0, r1_only=0, qivw_only=1,
                                                r1_minus_qivw_ms=[40]))
        self.assertEqual(row["by_word"][2], dict(both=0, neither=1, r1_only=1, qivw_only=0,
                                                r1_minus_qivw_ms=[]))
        self.assertEqual(soak.callback_score([(1, 1281)], [], 1281), ({}, [(1, 1281)]))
        with self.assertRaises(ValueError):
            soak.callback_score([], [(1, 0, 640), (2, 1280, 1920)], 6400)
        with self.assertRaises(ValueError):
            soak.callback_score([(2, 641)], [], 1280)

    def test_reference_plan_and_execution(self):
        def invoke(*args):
            output = io.StringIO()
            with patch("sys.argv", ["soak", "--root", ".", *args]), redirect_stdout(output):
                soak.main()
            return [json.loads(line) for line in output.getvalue().splitlines()]

        clips = {"a": bytes(1280), "b": bytes(1280)}
        with patch.object(soak, "load", return_value=({"s": list(clips)}, clips)), \
                patch.object(soak, "development_clips", return_value=[(1, b"ab"*640)]):
            rows = invoke("--plan")
            self.assertEqual([r["samples"] for r in rows], [1280, 1920])
            reference = [dict(r, slots=[1]*i, delivery_samples=[1280]*i, completed=True)
                         for i, r in enumerate(rows)]
            def opened(*args, **kwargs):
                return io.StringIO("\n".join(map(json.dumps, reference)))

            def replay(path, data, targets, *, feed_only):
                self.assertTrue(feed_only)
                return dict(identity=["model", "pack"], event_sha256="e", bounds_sha256="b",
                            callbacks=[(1, 1280)] if targets else [])

            with patch.object(soak.Path, "open", opened), patch.object(soak, "run", replay), \
                    patch.object(soak.Path, "read_bytes", lambda p: p.name.encode()):
                report, = invoke("--reference", "mock", "--baseline", "a", "--candidate", "b")
                self.assertEqual(report["mixed"]["candidate"]["paired"]["by_word"]["1"]["both"], 1)
                self.assertEqual(report["negative"]["baseline"]["paired"]["qivw_extra"], [])
                def installed(path, data, targets, *, feed_only, sdk_identity):
                    self.assertTrue(feed_only)
                    self.assertEqual(sdk_identity, soak.sdk_models()[int(path.name == "b")])
                    return dict(callbacks=[(1, 1280 if path.name == "b" else 1920)] if targets else [])

                with patch.object(soak, "run", installed):
                    sdk, = invoke("--reference", "mock", "--baseline", "a", "--candidate", "b", "--xiao-sdk")
                    self.assertFalse(sdk["mixed"]["equal"])
                    self.assertEqual(sdk["mixed"]["differences"], ["callbacks"])
                    self.assertEqual(sdk["mixed"]["candidate"]["paired"]["by_word"]["1"]["both"], 1)
                    self.assertEqual(sdk["mixed"]["callback_changes"]["shifts"][0]["delta_ms"], -40)
                reference.pop()
                with self.assertRaises(ValueError):
                    invoke("--reference", "mock", "--dry-run")

    def test_extra_absolute_bounds(self):
        start = 100001
        with patch.object(soak.subprocess, "run", side_effect=lambda cmd, input, **kw:
                          result(samples=len(input)//2)):
            out = soak.windows("unused", bytes(240000), [(2, start, start + 2000)], details=True)
        self.assertEqual(out["local"]["extra_bounds"],
                         [(0, 2, start, start + 2000, 1, 4560, 5040)])
        self.assertEqual(out["quiet"]["extras"], 1)

    def test_window_phase_and_missed_control(self):
        start = 100001
        data = b"aa" * start + b"bb" * 2000 + b"cc" * 16000
        captured = []

        def run(cmd, input, **kwargs):
            captured.append(input)
            return CompletedProcess(cmd, 0, b"", f"bytes={len(input)} events=0 ".encode())

        with patch.object(soak.subprocess, "run", side_effect=run):
            out = soak.windows("unused", data, [(1, start, start + 2000)])
        self.assertEqual(out["local"]["missed"], [0])
        self.assertEqual(out["quiet"]["missed"], [0])
        self.assertEqual(captured[0], data[3840*2:])
        self.assertEqual(captured[1], bytes(2*(start-3840)) + b"bb"*2000 + bytes(32000))

    def test_order_and_both_ends(self):
        data, targets = soak.assemble([b"aa", b"bb", b"cc", b"dd"], [(2, b"1122"), (1, b"33")])
        self.assertEqual(data, b"aa1122bb33ccdd")
        self.assertEqual(targets, [(2, 1, 3), (1, 4, 5)])
        with self.assertRaises(ValueError):
            soak.assemble([b"aa"], [(1, b"bb")])

    def test_first_peak_and_word_required(self):
        self.assertEqual(soak.score(result(), 1281, [(1, 719, 900)])["matched"], [1, 0])
        for targets in ([], [(1, 720, 1200)], [(2, 0, 1200)]):
            self.assertEqual(soak.score(result(), 1281, targets)["extras"], [(1, 1200)])
        self.assertEqual(soak.score(result(end=5520, trace=b"R1_BOUNDS 1 0 10", samples=5520),
                                    5520, [(1, 0, 720)])["matched"], [1, 0])
        self.assertEqual(soak.score(result(end=6000, trace=b"R1_BOUNDS 1 0 11", samples=6000),
                                    6000, [(1, 0, 720)])["matched"], [0, 0])

    def test_reject_incomplete_and_invalid_bounds(self):
        for value in (result(word=2), result(end=1201), result(trace=b""),
                      result(trace=b"R1_BOUNDS 1 -1 1"), result(trace=b"R1_BOUNDS 1 2 1")):
            with self.assertRaises(ValueError):
                soak.score(value, 1281, [])
        empty = CompletedProcess([], 0, b"", b"bytes=2562 events=0 ")
        self.assertEqual(soak.score(empty, 1281, [])["events"], 0)
        with self.assertRaises(ValueError):
            soak.score(empty, 1281, [(1, 0, 1000)])


class Delivery(unittest.TestCase):
    def test_sdk_without_peak_trace(self):
        base, candidate = soak.sdk_models()
        sample = result(samples=1280, trace=b"R1_DELIVERY 1 1280\nR1_FEED_ONLY block 1280\nR1_DELIVERY_COMPLETE 1280")
        sample.stderr += ("model=%s pack=%s" % candidate).encode()
        self.assertEqual(soak.sdk_score(sample, 1280, [], candidate)["callbacks"], [(1, 1280)])
        with self.assertRaisesRegex(ValueError, "SDK model"):
            soak.sdk_score(sample, 1280, [], base)
        with self.assertRaisesRegex(ValueError, "SDK pack"):
            soak.sdk_score(sample, 1280, [], (candidate[0], "bad"))
        with self.assertRaisesRegex(ValueError, "Missing trace"):
            soak.score(sample, 1280, [])
        sample.stderr = sample.stderr.replace(b"R1_DELIVERY_COMPLETE", b"missing")
        with self.assertRaisesRegex(ValueError, "delivery completion"):
            soak.sdk_score(sample, 1280, [], candidate)

    def test_feed_only_reference_is_separate(self):
        lengths = {"key": 1281}
        for live in (False, True):
            row = dict(field.delivery_identity("key", 1281, live), completed=True,
                       slots=[1], delivery_samples=[1281])
            line = json.dumps(row)
            self.assertEqual(field.delivery_reference([line], lengths, live),
                             ({"key": [1]}, {"key": [1281]}))
            with self.assertRaises(ValueError):
                field.delivery_reference([line], lengths, not live)

    def test_feed_marker_required_even_without_callbacks(self):
        marker = b"R1_FEED_ONLY block 1281\n"
        stats = b"R1_DELIVERY_COMPLETE 1281\nbytes=2562 events=0 "
        def read(prefix, mode):
            return field.observed_delivery(CompletedProcess([], 0, b"", prefix+stats), 1281, mode)
        self.assertEqual(read(marker, "block"), ([], []))
        for prefix, mode in ((b"", "block"), (marker, None), (marker, "split"),
                             (marker*2, "block"), (marker.replace(b"1281", b"1280"), "block")):
            with self.assertRaises(ValueError):
                read(prefix, mode)

    def test_reference(self):
        row = dict(field.delivery_identity("key", 1281), completed=True,
                   slots=[1, 0], delivery_samples=[640, 1281])
        lengths = {"key": 1281}
        self.assertEqual(field.delivery_reference([json.dumps(row)], lengths),
                         ({"key": [1, 2]}, {"key": [640, 1281]}))
        for patch in (dict(protocol=field.pair.PROTOCOL), dict(completed=False),
                      dict(slots=[0]), dict(delivery_samples=None), dict(extra=1),
                      dict(slots=[True, 1]), dict(resource_sha256="bad")):
            with self.assertRaises(ValueError):
                field.delivery_reference([json.dumps(dict(row, **patch))], lengths)
        for lines in ([], [json.dumps(row)] * 2):
            with self.assertRaises(ValueError):
                field.delivery_reference(lines, lengths)

    def test_block_order_and_tail(self):
        for values in ([1, 640], [0, 640], [640, True], [1280, 640], [640, 1920]):
            with self.assertRaises(ValueError):
                field.validate_delivery(values, 2, 1281)
        field.validate_delivery([640, 640, 1281], 3, 1281)
        field.validate_delivery([], 0, 1281)

    def test_candidate_timing(self):
        trace = b"R1_DELIVERY 1 1280\nR1_DELIVERY_COMPLETE 1281"
        marker = b"R1_FEED_ONLY block 1281\n"
        with self.assertRaises(ValueError):
            field.observed_delivery(result(trace=marker+trace), 1281, "block")
        marked = trace.replace(b"R1_DELIVERY_COMPLETE", marker+b"R1_DELIVERY_COMPLETE")
        self.assertEqual(field.observed_delivery(result(trace=marked), 1281, "block"), ([1], [1280]))
        self.assertEqual(field.observed_delivery(result(trace=trace), 1281), ([1], [1280]))
        for bad in (b"", trace.splitlines()[0], trace.replace(b"1280", b"640"),
                    trace.replace(b"1 1280", b"2 1280"), trace.replace(b"1281", b"1280")):
            with self.assertRaises(ValueError):
                field.observed_delivery(result(trace=bad), 1281)

    def test_joint_correct_only(self):
        cases = {k: ("development", 1, None, 1920) for k in "abcd"}
        cases["e"] = ("development", 2, None, 1920)
        candidate = dict(a=[1], b=[1], c=[1, 1], d=[1], e=[])
        reference = dict(a=[1], b=[1], c=[1], d=[2], e=[2])
        rows = field.delivery_summary(cases, candidate, reference, dict(a=[640], b=[1280]),
                                      dict(a=[1920], b=[640]))
        self.assertEqual(rows[0]["paired"], 2)
        self.assertEqual(rows[0]["median_r1_minus_qivw_ms"], -20)
        self.assertIsNone(rows[1]["median_r1_minus_qivw_ms"])
