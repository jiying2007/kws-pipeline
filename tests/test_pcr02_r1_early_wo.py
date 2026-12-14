import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_early_wo as early


class EarlierWO(unittest.TestCase):
    def test_scene_groups_require_all_verified_pcm(self):
        from hashlib import sha256
        nodes = {7: ("test", 1, b"pcm"), 8: ("negative", 0, b"other")}
        waves = [bytes([i, 0]) for i in range(12)]
        keys = [sha256(w).hexdigest() for w in waves]
        jobs = [("room_positive", key, 1, w) for key, w in zip(keys, waves)]
        with patch.object(early.room_pack, "sources", return_value=(nodes, [])), \
                patch.object(early.room_pack, "seeds", return_value=[11]), \
                patch.object(early.room_pack, "render", return_value=(1, waves)):
            groups = early.scene_groups(None, "anchor", jobs[::-1], True)
            self.assertEqual(groups[keys[5]], "test/7/room")
            self.assertEqual(groups[keys[6]], "test/7/room_motor")
            for bad in (jobs[:-1], jobs + jobs[:1], jobs[:-1]+jobs[:1]):
                with self.assertRaises(ValueError):
                    early.scene_groups(None, "anchor", bad, True)

    def test_protect_cannot_train_on_evaluation_room_positives(self):
        from hashlib import sha256
        import io
        key = sha256(b"ab").hexdigest()
        jobs = [("room_positive", key, 1, b"ab")]
        argv = ["study", "--root", ".", "--replay", __file__, "--study", __file__,
                "--rooms", ".", "--guard", ".", "--protect", "--positives", "--dry-run"]
        with patch("sys.argv", argv), patch("sys.stderr", new_callable=io.StringIO) as err, \
                patch.object(early.adapt, "corpus", return_value=([], [])), \
                patch.object(early.forecast, "rooms", return_value=[("neg", b"cd", 1)]), \
                patch.object(early, "cases", return_value=jobs), self.assertRaises(SystemExit):
            early.main()
        self.assertIn("overlap", err.getvalue())

    def test_feature_mode_refuses_out_of_range_selector(self):
        from types import SimpleNamespace
        result = SimpleNamespace(stderr=b"TEMPO_COUNTS 1 0 0\nTEMPO_FRAME 2 " + b"0 "*141)
        with patch.object(early.adapt, "run", return_value=(None, result)), \
                patch.object(early.clock.pending, "identity", return_value=(early.pack.PACK, early.fit.s.t.PACK)), \
                patch.object(early.clock.field, "observed_delivery", return_value=([], [])):
            with self.assertRaisesRegex(ValueError, "feature"):
                early.study(None, bytes(1440))

    def test_callback_gain_requires_a_unique_correct_word(self):
        baseline = [(1, 1920)]
        result = early.outcome(1, baseline, [(1, 1280)])
        self.assertEqual((result["earlier"], result["saved_samples"]), (1, 640))
        for new in ([], [(2, 1280)], [(1, 1280), (1, 1920)]):
            result = early.outcome(1, baseline, new)
            self.assertEqual((result["lost"], result["earlier"]), (1, 0))

    def test_negative_trigger_and_recovery_are_paired(self):
        self.assertEqual(early.outcome(0, [], [(1, 640)])["added"], 1)
        self.assertEqual(early.outcome(0, [(2, 640)], [])["lost"], 1)
        self.assertEqual(early.outcome(1, [(1, 640)], [(1, 1280)])["saved_samples"], -640)

    def test_three_phases_grouped_by_source_before_padding(self):
        seen = b"ab"*640
        other = b"cd"*640
        with patch.object(early.clock.pending, "development_clips", return_value=[(1, seen), (1, other)]), \
                patch.object(early.clock.pending, "cases", return_value=[]):
            rows = list(early.cases(None, [(0, "test", (1, 2, 3, 4), seen)], None))
        self.assertEqual([row[0] for row in rows], ["train/K1"]*3 + ["other/K1"]*3)
        for index, (_, (i, ms), _, audio) in enumerate(rows):
            self.assertEqual(ms, 10*(index%3))
            self.assertEqual(audio, bytes(ms*32)+(seen, other)[i]+bytes(16000))
