"""Native lifecycle checks with synthetic callback transcripts."""
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_switch as switch


class Switch(unittest.TestCase):
    def test_twelve_frame_queue_and_footprint(self):
        control = [(1, 4), (2, 42)]
        for size in ("19536", "1", "-2"):
            rows = ("bounded peak=13 full=0 stale=1 gaps=0 bytes=58720\n"
                    f"capacity depth=12 backlog=12 queue={size}\nretained_json=new")
            result = SimpleNamespace(stdout=b"old\nnew\n", stderr=rows.encode())
            with patch.object(switch, "direct", side_effect=[[(1, 4)], [(2, 37)]]), \
                    patch.object(switch, "callbacks", return_value=control), \
                    patch.object(switch.subprocess, "run", return_value=result) as run:
                if size == "19536":
                    counts = switch.pipeline_trial((), bytes(60000), None, control, True, (12, 12))
                    self.assertEqual(counts["queue_size_19536"], 1)
                    self.assertEqual(counts["full"], 0)
                    self.assertEqual(run.call_args.args[0][-2:], ["12", "12"])
                else:
                    with self.assertRaises(ValueError):
                        switch.pipeline_trial((), bytes(60000), None, control, True, (12, 12))

    def test_bounded_consumer_checks_gap_and_capacity(self):
        valid = b"bounded peak=9 full=4 stale=1 gaps=1 bytes=53600"
        control = [(1, 4), (2, 42)]
        for line in (valid, valid.replace(b"peak=9", b"peak=8"), valid.replace(b"gaps=1", b"gaps=0"),
                     valid.replace(b"53600", b"53602"), valid.replace(b"full=4", b"full=5")):
            result = SimpleNamespace(stdout=b"old\nnew\n", stderr=line+b"\nretained_json=new")
            with patch.object(switch, "direct", side_effect=[[(1, 4)], [(2, 37)]]), \
                    patch.object(switch, "callbacks", return_value=control), \
                    patch.object(switch.subprocess, "run", return_value=result) as run:
                if line == valid:
                    counts = switch.pipeline_trial((), bytes(60000), None, control, True)
                    self.assertEqual(counts["full"], 4)
                    self.assertEqual(run.call_args.args[0], ["--bounded", "4", "42"])
                else:
                    with self.assertRaisesRegex(ValueError, "bounded queue accounting"):
                        switch.pipeline_trial((), bytes(60000), None, control, True)

    def test_delayed_consumer_cannot_substitute_old_payload(self):
        result = SimpleNamespace(stdout=b"old\nnew\n", stderr=b"retained_json=old")
        control = [(1, 4), (2, 42)]
        with patch.object(switch, "direct", side_effect=[[(1, 4)], [(2, 37)]]), \
                patch.object(switch, "callbacks", return_value=control), \
                patch.object(switch.subprocess, "run", return_value=result):
            with self.assertRaisesRegex(ValueError, "payload mismatch"):
                switch.pipeline_trial((), bytes(60000), None, control)

    def test_delayed_consumer_checks_byte_counts_and_events(self):
        valid = b"pipeline commit=1 capture=2 invalid=2 old_bytes=6400 new_bytes=53600 control=2 kept=1"
        control = [(1, 4), (2, 42)]
        for line in (valid, b"", valid+b"\n"+valid, valid.replace(b"53600", b"53599"),
                     valid.replace(b"kept=1", b"kept=2"), valid.replace(b"commit=1", b"commit=0")):
            with patch.object(switch, "direct", side_effect=[[(1, 4)], [(2, 37)]]), \
                    patch.object(switch, "callbacks", return_value=control), \
                    patch.object(switch.subprocess, "run", return_value=SimpleNamespace(
                        stdout=b"old\nnew\n", stderr=line+b"\nretained_json=new")):
                if line == valid:
                    result = switch.pipeline_trial((), bytes(60000), None, control)
                    self.assertEqual(result["old_bytes"], 6400)
                    self.assertEqual(result["kept_event"], 1)
                else:
                    with self.assertRaisesRegex(ValueError, "delayed consumer accounting"):
                        switch.pipeline_trial((), bytes(60000), None, control)

    def test_input_identity_on_detection_and_plain_audio(self):
        control = [(1, 4), (2, 42)]
        for corrupt in (False, True):
            results = []
            for hits, posts in ((1, 1), (2, 1), (2, 2)):
                line = f"input hits={hits} posts={posts} rejected_pcm=1 bytes=58720"
                if corrupt and posts == 2:
                    line = line.replace("rejected_pcm=1", "rejected_pcm=0")
                results.append(SimpleNamespace(stderr=line.encode()+
                    b"\ninflight late_post=0 late_pcm=0 closing_post=0 closing_pcm=0\n"))
            with patch.object(switch, "direct", side_effect=[[(1, 4)], [(2, 37)]]*2+
                              [[(1, 4)], [(2, 36)]]), \
                    patch.object(switch, "callbacks", return_value=control), \
                    patch.object(switch.subprocess, "run", side_effect=results) as run:
                if corrupt:
                    with self.assertRaisesRegex(ValueError, "input token"):
                        switch.input_trial((), bytes(60000), None, control)
                else:
                    counts = switch.input_trial((), bytes(60000), None, control)
                    self.assertEqual(counts, {"pre": 1, "hit": 1, "pcm": 1})
                    self.assertEqual([c.args[0][-1] for c in run.call_args_list], ["4", "4", "5"])

    def test_fence_requires_drop_and_no_dispatch(self):
        control = [(1, 4), (2, 42)]
        raw = b"inflight late_post=1 late_pcm=1 closing_post=0 closing_pcm=0"
        drain = b"inflight late_post=0 late_pcm=0 closing_post=1 closing_pcm=1"
        fence = b"inflight late_post=0 late_pcm=0 closing_post=0 closing_pcm=0\n"
        valid = b"fence rejected_post=1 rejected_pcm=1 accepted_post=1 bytes=58720"
        for line in (valid, b"", valid+b"\npost_probe detected=1", valid.replace(b"58720", b"60000")):
            results = [SimpleNamespace(stderr=x) for x in (raw, drain, fence+line)]
            with patch.object(switch, "direct", side_effect=[[(1, 4)], [(2, 37)]]), \
                    patch.object(switch, "callbacks", return_value=control), \
                    patch.object(switch.subprocess, "run", side_effect=results):
                if line == valid:
                    counts = switch.inflight((), bytes(60000), None, control, True)
                    self.assertEqual(counts["fence_rejected_post"], 1)
                else:
                    with self.assertRaisesRegex(ValueError, "Stale completion"):
                        switch.inflight((), bytes(60000), None, control, True)

    def test_inflight_accounting(self):
        control = [(1, 4), (2, 42)]
        raw = b"inflight late_post=1 late_pcm=1 closing_post=0 closing_pcm=0"
        drain = b"inflight late_post=0 late_pcm=0 closing_post=1 closing_pcm=1"
        for line in (drain, raw, b"", drain+b"\n"+drain):
            results = [SimpleNamespace(stderr=x) for x in (raw, line)]
            with patch.object(switch, "direct", side_effect=[[(1, 4)], [(2, 37)]]), \
                    patch.object(switch, "callbacks", return_value=control), \
                    patch.object(switch.subprocess, "run", side_effect=results):
                if line == drain:
                    counts = switch.inflight((), bytes(60000), None, control)
                    self.assertEqual(counts["raw_late_post"], 1)
                    self.assertEqual(counts["drain_late_pcm"], 0)
                else:
                    with self.assertRaisesRegex(ValueError, "accounting"):
                        switch.inflight((), bytes(60000), None, control)

    def test_inflight_requires_second_word(self):
        with patch.object(switch, "direct", side_effect=[[(2, 5)], []]):
            with self.assertRaisesRegex(ValueError, "recovery"):
                switch.inflight((), bytes(60000), None, [(2, 5), (1, 39)])

    def test_callback_blocks(self):
        event = dict(engine="kws", rlt=[dict(keyword="小窝小窝", slot=0, confidence=-1)])
        result = SimpleNamespace(stdout=(json.dumps(event).encode()+b"\n")*2)
        for blocks in ([0, 2], [1], [-1, 0], [2, 1], [1, 3]):
            result.stderr = b"forwarded=2562 hits=2 posts=2\n" + b"".join(
                f"hit_block={n}\n".encode() for n in blocks)
            if blocks == [0, 2]:
                self.assertEqual(switch.callbacks(result, 2562), [(2, 0), (2, 2)])
            else:
                with self.assertRaises(ValueError):
                    switch.callbacks(result, 2562)

    def test_split_control_is_relative_to_first_new_block(self):
        full = [(1, 4), (2, 41)]
        rows = [[], [(1, 4)], full, [], [(2, 33)], [(1, 4)], [(2, 38)]]
        with patch.object(switch, "direct", side_effect=rows), patch.object(switch, "compare") as check:
            counts = switch.trial(((), None, 1, bytes(5000), bytes(5000)))
        self.assertEqual(counts["k1"], 1)
        self.assertEqual(check.call_count, 9)
        modes = {call.args[3:]: call.args[2] for call in check.call_args_list}
        self.assertEqual(modes[()], full)
        for mode in ("--pause", "--restart", "--toggle"):
            self.assertEqual(modes[mode, "5120"], [(2, 37)])
            self.assertEqual(modes[mode, "6400"], [(1, 4), (2, 43)])
        self.assertEqual(modes["--scene", "5120"], full)
        self.assertEqual(modes["--scene", "6400"], full)

    def test_wrong_word_control_rejected(self):
        with patch.object(switch, "direct", side_effect=[[], [(1, 4)], [(1, 4), (1, 41)]]):
            with self.assertRaises(ValueError):
                switch.trial(((), None, 1, bytes(5000), bytes(5000)))
