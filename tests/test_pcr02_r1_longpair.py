import unittest
from unittest.mock import patch
from subprocess import CompletedProcess

from tools.codex_assets import pcr02_r1_longpair as pair


class LongPairTest(unittest.TestCase):
    def test_join_alignment(self):
        def run(cmd, input, **kwargs):
            text = b'{"keyword_id":1,"slot":1,"end_sample":97200}'
            stats = f"R1_BOUNDS 1 199 201\nbytes={len(input)} events=1 ".encode()
            return CompletedProcess(cmd, 0, text, stats)
        with patch.object(pair.subprocess, "run", side_effect=run):
            out = pair.junction("unused", bytes(250000), (2, 96001, 97001), 800)
        self.assertEqual(out["initial"]["local"], [(1, 239, 1199)])
        self.assertEqual(out["phases"]["pair"], {"1": 30})
        with self.assertRaises(ValueError):
            pair.junction("unused", bytes(400), (2, 100, 200), 20)

    def test_split_and_transcript(self):
        rows = ["a_1.wav\t你好", "b_2.wav\t你好米"]
        self.assertEqual(pair.names(rows, {"a"}, {"b"}), (["16k_wav_file/a_1.wav"], 2))
        for invalid in (rows * 2, ["a_1.wav\t你好小窝"], ["c_3.wav\t你好"]):
            with self.assertRaises(ValueError):
                pair.names(invalid, {"a"}, {"b"})
        with self.assertRaises(ValueError):
            pair.names(rows, {"a"}, {"a", "b"})

    def test_matched_slots_and_strict_end(self):
        clean = {"x": (1, b"ab"), "n": (0, b"nn"), "y": (2, b"cd")}
        probes, meta = pair.plans(clean, {"x": b"aaaabb", "y": b"dddd"}, repeats=2)
        self.assertEqual(meta, [(1, 0), (2, 2)] * 2)
        self.assertEqual(probes["clean"][0][1], b"ab" + bytes(4))
        neg = [b"nn"] * 10
        _, targets = pair.assemble(neg, probes["clean"])
        self.assertEqual(targets, pair.assemble(neg, probes["far"])[1])
        strict = pair.original_ends(targets, meta, clean)
        self.assertEqual([stop - start for _, start, stop in strict], [1] * 4)
        with self.assertRaises(ValueError):
            pair.original_ends(targets, meta[:-1], clean)
        with self.assertRaises(ValueError):
            pair.plans(clean, {"x": b"", "y": b"yy"})

    def test_paired_changes(self):
        meta = [(1, 0), (2, 4)] * 2
        clean = dict(missed=[0], matched=[1, 2])
        far = dict(missed=[1, 2], matched=[1, 1])
        rows = pair.compare(meta, clean, far)
        self.assertEqual(rows[0]["gained"], 1)
        self.assertEqual(rows[0]["lost"], 1)
        self.assertEqual(rows[4]["lost"], 1)
        with self.assertRaises(ValueError):
            pair.compare(meta, clean, dict(missed=[7], matched=[2, 2]))
        with self.assertRaises(ValueError):
            pair.compare(meta, clean, dict(missed=[], matched=[2, 1]))
