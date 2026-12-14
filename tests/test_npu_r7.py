import copy
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.codex_assets.npu_r7_train import enrich, PROFILES
from tools.codex_assets.npu_r7_review import admission
from tools.codex_assets.npu_r7_eval import score


class SceneTest(unittest.TestCase):
    def test_train_only(self):
        rows = [({"file_sha256": str(i)}, None, bytes(10), i % 3, [1]) for i in range(20)]
        clean = {str(i): (i % 3, bytes(10)) for i in range(20)}
        matrix = {k: {str(i): bytes(12) for i in range(12)} for k in PROFILES["media"]}
        groups = {"train": rows[:12], "development_a": rows[12:]}
        x, refs, extra = enrich(groups, clean, matrix, "media")
        self.assertEqual((len(x), len(refs), len(extra)), (48, 48, 36))
        self.assertEqual([r[0] for r in x], [r[0] for r in refs])
        self.assertEqual(set(k for _, k, _ in extra), set(map(str, range(12))))
        groups["development_a"].append(rows[0])
        with self.assertRaises(ValueError):
            enrich(groups, clean, matrix, "media")
        groups["development_a"].pop()
        clean["1"] = (1, bytes(12))
        with self.assertRaises(ValueError):
            enrich(groups, clean, matrix, "media")

    def test_reject_duplicate_and_mixed_backend(self):
        rows = [dict(name=name, label=word, pcm=str(i), events=[])
                for i, (name, word) in enumerate([("mid_media_v2", 1), ("rear_playback", 2),
                                                ("spark_tail_0", 0), ("cosy_tail_250", 2)])]
        base = dict(bridge="A", offline=False, results=rows)
        new = copy.deepcopy(base)
        self.assertIn("no_playback_gain", admission(base, new))
        new["results"][0]["events"] = [[4, 1]]
        self.assertEqual(admission(base, new), [])
        new["results"][2]["events"] = [[4, 1], [12, 2]]
        new["results"][3]["events"] = [[8, 2], [11, 1]]
        self.assertEqual(score(new["results"])["tail_0"][2], 2)
        self.assertCountEqual(admission(base, new), ["tail_0:extra_event", "tail_250:extra_event"])
        for key in ("bridge", "offline"):
            with self.assertRaises(ValueError):
                admission(base, dict(new, **{key: "changed"}))
        with self.assertRaises(ValueError):
            admission(base, dict(new, results=list(reversed(new["results"]))))
