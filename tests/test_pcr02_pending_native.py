import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_pending_native as pending


class PendingNative(unittest.TestCase):
    def test_phase_grid_and_target_attribution(self):
        pcm = bytes(16000)

        def replay(exe, audio):
            shift = (len(audio)-len(pcm))//2
            # Earlier K2 must not mask a K1 substitution in the target.
            w = 2 if exe == "b" else 1
            peaks = [(2, shift+50, shift+500), (w, shift+1100, shift+1800)]
            return peaks, [(word, (end-1)//640) for word, _, end in peaks]

        with patch.object(pending, "delivery", side_effect=replay), \
             patch.object(pending, "bounds", side_effect=lambda proc, ids: proc), \
             patch.object(pending, "native") as run:
            rows = pending.phases(pcm, (2, 1000, 2000), ["a", "b"], ["x", "y"])
        self.assertEqual(run.call_count, 24)
        self.assertEqual([r["shift"] for r in rows], list(range(0, 1920, 160)))
        for r in rows:
            self.assertFalse(r["before"]["hit"])
            self.assertTrue(r["after"]["hit"])
            self.assertEqual(r["after"]["peaks"], [(2, 1100, 1800)])
            self.assertEqual(r["after"]["events"][-1], (2, (r["shift"]+1799)//640))

    def test_submission_not_dependency(self):
        result = SimpleNamespace(stdout=b'{"keyword_id":1,"slot":1,"end_sample":720}\n',
                                 stderr=b"")
        with patch.object(pending.subprocess, "run", return_value=result), \
             patch.object(pending, "identity", return_value=(pending.FOLDED, pending.PACK)), \
             patch.object(pending, "observed_delivery", return_value=([1], [3200])):
            self.assertEqual(pending.direct("replay", bytes(6400)), [(1, 4)])

    def test_accounting(self):
        row = {"engine": "kws", "rlt": [{"keyword": "小窝小窝", "slot": 0, "confidence": -1}]}
        result = SimpleNamespace(stdout=json.dumps(row).encode(),
                                 stderr=b"hit_block=4\nforwarded=6400 hits=1 posts=1\n")
        pending.verify(result, 6400, [(2, 4)])
        for wrong in ([], [(1, 4)], [(2, 3)]):
            with self.assertRaises(ValueError):
                pending.verify(result, 6400, wrong)
        for bad in (b"hit_block=4\n", b"hit_block=4\nhit_block=4\nforwarded=6400 hits=1 posts=1\n",
                    b"hit_block=4\nforwarded=6400 hits=1 posts=0\n"):
            result.stderr = bad
            with self.assertRaises(ValueError):
                pending.verify(result, 6400, [(2, 4)])

    def test_cut_discards_pending_only_for_stop_or_discontinuity(self):
        before, after = [(1, 0), (1, 2)], [(1, 0), (2, 5)]
        audio = bytes(12800)
        with patch.object(pending, "direct", side_effect=[before, after, before, [(1, 33), (2, 38)]]), \
             patch.object(pending, "native") as run:
            row = pending.check(115, audio, 3840, ["a", "b"], ["x", "y"], True)
            self.assertEqual(row["resumed"], [(1, 0), (1, 36), (2, 41)])
            self.assertEqual(row["delta_ms"], 120)
            calls = [c.args for c in run.call_args_list]
            self.assertEqual(calls[2], ("y", audio[:3840], [(1, 0)]))
            self.assertEqual(calls[3], ("y", audio, after, "--scene", "3840"))
            self.assertEqual([c[3] for c in calls[4:]], ["--pause", "--toggle", "--restart"])
            self.assertTrue(all(c[2] == row["resumed"] for c in calls[4:]))

    def test_strict_immediate_callback_survives_cut_exactly_once(self):
        audio = bytes(12800)
        a = [(1, 0), (1, 2)]
        with patch.object(pending, "direct", side_effect=[a, a, a, [(1, 33), (1, 35)]]), \
             patch.object(pending, "native") as run:
            row = pending.check(602, audio, 3840, ["a", "b"], ["x", "y"], True, strict=True)
            self.assertEqual(row["delta_ms"], 0)
            self.assertEqual(run.call_args_list[2].args[2], a)
            expected = a + [(1, 36), (1, 38)]
            self.assertEqual(row["resumed"], expected)
            self.assertEqual([c.args[2] for c in run.call_args_list[4:]], [expected]*3)
        for i, end in ((602, 3), (231, 2)):
            with patch.object(pending, "direct", side_effect=[a, [(1, 0), (1, end)]]):
                with self.assertRaises(ValueError):
                    pending.check(i, audio, 3840, ["a", "b"], ["x", "y"], False, strict=True)

    def test_extended_deadline_cut_uses_final_submission(self):
        a, b = [(1, 99)], [(2, 110)]
        pcm = bytes(120*1280)
        with patch.object(pending, "direct", side_effect=[a, b, [(1, 109)], [(2, 146)]]), \
             patch.object(pending, "native") as run:
            row = pending.check(115, pcm, 128000, ["a", "b"], ["x", "y"], True,
                                strict=True, late=True)
            self.assertEqual(row["late_cut"], 140800)
            self.assertEqual(row["resumed"], [(2, 256)])
            self.assertEqual(run.call_args_list[2].args, ("y", pcm[:140800], []))
        with patch.object(pending, "direct", side_effect=[a, b, a]), patch.object(pending, "native"):
            with self.assertRaisesRegex(ValueError, "finite K1"):
                pending.check(115, pcm, 128000, ["a", "b"], ["x", "y"], True,
                              strict=True, late=True)

    def test_missing_delay_fails(self):
        with patch.object(pending, "direct", return_value=[(1, 2)]):
            with self.assertRaises(ValueError):
                pending.check(602, bytes(12800), 3840, ["a", "b"], ["x", "y"], False)
