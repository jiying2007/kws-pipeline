import unittest
from types import SimpleNamespace
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_join_audit as joins


class JoinAuditTest(unittest.TestCase):
    def test_phase_sweep_counts_all_same_word_events(self):
        def replay(exe, pcm):
            return [(1, 1, 2)] + [(2, 1, 2)] * (len(pcm)//32 if exe == "old" else 1)
        with patch.object(joins, "events", side_effect=replay):
            counts = joins.phase_counts(bytes(2), ("old", "new"), 2)
        self.assertEqual(counts, [[ms, 1] for ms in range(30)])

    def test_isolation_preserves_sample_phase(self):
        pcm = bytes(range(20))
        self.assertEqual(joins.isolated(pcm, 1, 9), bytes(2)+pcm[2:18]+bytes(2))
        for a, b in ((-1, 2), (2, 1), (0, 11), (4, 4)):
            with self.assertRaises(ValueError):
                joins.isolated(pcm, a, b)

    def test_dependency_must_match_output_and_precede_delivery(self):
        pr = SimpleNamespace(stderr=b"R1_BOUNDS 2 0 1", stdout=b'{"end_sample":1200}')
        with patch.object(joins.audit, "replay", return_value=(pr, [(2, 1280)])):
            self.assertEqual(joins.events("exe", bytes(2560)), [(2, 720, 1200)])
            for bad in (b"", b"R1_BOUNDS 1 0 1", b"R1_BOUNDS 2 0 2", b"R1_BOUNDS 2 2 1"):
                pr.stderr = bad
                with self.assertRaises(ValueError):
                    joins.events("exe", bytes(2560))
            pr.stderr = b"R1_BOUNDS 2 0 1"
            pr.stdout = b'{"end_sample":720}'
            with self.assertRaises(ValueError):
                joins.events("exe", bytes(2560))

    def test_endpoint_shift_is_visible(self):
        clips = [(0, bytes([i])*20000) for i in range(6)]
        ends = [10000*i for i in range(1, 7)]
        job = (61, 50000, 0, b"".join(p for _, p in clips), clips, ends,
               {x: i for i, (_, x) in enumerate(clips)})
        with patch.object(joins, "events", side_effect=[[(2, 40000, 50000)],
                                                      [(2, 40000, 50480)], [], []]):
            row = joins.inspect(job, ("old", "new"), None)
        self.assertFalse(row["retained"])
        self.assertEqual(len(row["after"]), 1)
        self.assertEqual([c["index"] for c in row["components"]], [3, 4])
