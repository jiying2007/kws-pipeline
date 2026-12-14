import json
import unittest
from unittest.mock import Mock, patch

from tools.codex_assets import pcr02_qivw_context as ctx


class ContextPair(unittest.TestCase):
    def setUp(self):
        self.source = {"a": (1, b"ab"*100), "b": (0, b"cd"*5000)}
        self.clips, self.index = ctx.prepare(self.source)

    def test_exact_bytes_and_no_padding_on_raw(self):
        items = {self.index[k]: v for k, v in self.clips.items()}
        self.assertEqual(len(items), 7)
        label, raw = self.source["a"]
        prefix = self.source["b"][1][:8960]
        self.assertEqual(items["alone", 1, 1], (0, prefix))
        self.assertEqual(items["raw", 0, None], (label, raw))
        self.assertEqual(items["silence", 0, None], (label, raw + bytes(8960)))
        self.assertEqual(items["context", 0, 1], (label, raw + prefix))
        self.assertEqual(items["context", 1, 1], (0, self.source["b"][1] + prefix))

    def test_bad_suffixes_and_collision(self):
        for invalid in (b"cd", bytes(ctx.N), b"cd"*6000):
            with self.assertRaises(ValueError):
                ctx.prepare(dict(self.source, extra=(0, invalid)))

    def test_vendor_mapping_complete_and_separate(self):
        rows = [json.dumps(dict(ctx.pair.identity(k, pcm), completed=True,
                                slots=[1] if label else []))
                for k, (label, pcm) in self.clips.items()]
        vendor = ctx.pair.read_vendor(rows[::-1], self.clips)
        obs = dict(vendor)
        for k, (group, i, _) in self.index.items():
            if i == 0 and group == "raw":
                obs[k] = []
            if group == "context":
                obs[k] = [2, 2]
        report = ctx.summarize(self.clips, self.index, obs, vendor, ["rejected", "accepted"])
        strata = report["by_source_review"]
        self.assertEqual(sum(g["clips"] for g in strata), len(self.clips) - 1)
        self.assertTrue(all(g["pairs"] for g in strata))
        self.assertEqual({g["review"] for g in strata if g["label"] == 1}, {"rejected"})
        self.assertEqual(report["qivw_exceptions"], [])
        pos, neg = report["r1_exceptions"]
        self.assertEqual((pos["raw"], pos["silence"]), ("miss", "hit"))
        self.assertEqual(pos["context"], {"wrong_or_multiple": 1})
        self.assertEqual(neg["context"], {"negative_trigger": 1})
        self.assertEqual(neg["differs_from_silence"], [1])
        group, = [g for g in report["groups"] if g["label"] == 1 and g["group"] == "context"]
        self.assertEqual(group["pairs"], [dict(qivw="hit", r1="wrong_or_multiple", count=1)])
        solo = ctx.summarize(self.clips, self.index, obs)
        self.assertNotIn("qivw_exceptions", solo)
        self.assertFalse(any(g["pairs"] for g in solo["groups"]))
        vendor.popitem()
        with self.assertRaises(ValueError):
            ctx.summarize(self.clips, self.index, obs, vendor)
        with self.assertRaises(ValueError):
            ctx.pair.read_vendor(rows[1:], self.clips)

    def test_delivery_from_original_eof_and_prefix_integrity(self):
        keys = {v: k for k, v in self.index.items()}
        events = {k: [] for k in self.clips}
        events[keys["silence", 0, None]] = [(1, 50, 110, 120)]
        key = keys["context", 0, 1]
        events[key] = [(1, 50, 110, 130)]
        stats = ctx.boundary_stats(self.clips, self.index, events)
        self.assertEqual(stats["crossing_delivery_samples"], {30: 1})
        self.assertEqual(stats["delivery_changed_same_ids"], 1)
        self.assertEqual(stats["ids_changed"], 0)
        events[key] = [(1, 50, 100, 130)]
        with self.assertRaisesRegex(ValueError, "earlier decision"):
            ctx.boundary_stats(self.clips, self.index, events)

    def test_reject_changed_replay(self):
        exe = Mock()
        exe.read_bytes.side_effect = [b"a", b"b"]
        with patch.object(ctx.pair, "replay", return_value=[]), self.assertRaisesRegex(
                ValueError, "Replay changed"):
            ctx.evaluate(exe, self.clips, self.index)

    def test_review_by_pcm_not_order(self):
        cases = {ctx.sha256(x).hexdigest(): (y, x) for y, x in self.source.values()}
        a, b = self.source.values()
        rows = [("g", 1, *b, "accepted"), ("g", 0, *a, "rejected")]
        with patch("tools.codex_assets.pcr02_r1_paths.reviewed", return_value=rows):
            self.assertEqual(ctx.review_labels(None, cases), ["rejected", "accepted"])
            rows.append(("g", 0, *a, "accepted"))
            with self.assertRaisesRegex(ValueError, "Conflicting"):
                ctx.review_labels(None, cases)
            del rows[1:]
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                ctx.review_labels(None, cases)

    def test_impulse_inclusive_spans_and_signed_controls(self):
        def detect(exe, pcm):
            tail = pcm[-ctx.N:]
            self.assertIn(sum(tail), (0, 1, 510))
            if tail[640:642] == b"\xff\xff":
                return [2]
            return [1] if any(tail[i*2] for i in (319, 320, 322)) else []

        exe = Mock()
        exe.read_bytes.return_value = b"fixed"
        with patch.object(ctx, "N", 646), patch.object(ctx.pair, "replay", side_effect=detect):
            result = ctx.impulse_scan(exe, self.source, 0)
            with self.assertRaises(ValueError):
                ctx.impulse_scan(exe, self.source, -1)
        self.assertEqual(result["changed_inclusive"], [[319, 320, [1]], [322, 322, [1]]])
        self.assertEqual(result["controls_320"], [(0, [], [1], [2]), (1, [], [1], [2])])
