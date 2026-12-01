"""Contract regressions use synthetic counters only, including both 40-hour upper bounds."""
import hashlib
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "research/english_kws_v7"))
import g5_metrics as g5


def pin(s):
    return hashlib.sha256(s.encode()).hexdigest()


def fixture(stage, cal_lock=None):
    n, r, hours = (4, 4, 20) if stage == "calibration" else (12, 8, 40)
    rows = []
    audio = {}
    for k in g5.CONDITIONS:
        for i in range(n):
            for j in range(r):
                uid = f"{stage}-{i}-{j}-{k}"
                rows.append(dict(id=uid, voice_family=f"{stage}-{i}", round=j, engine=stage, scene=str(j), condition=k))
                audio[uid] = dict(generation="returned", pcm_sha256=pin(uid), samples=2000, word_end_sample=1300,
                                  acoustic_id=k, phoneme_receipt_sha256=pin(uid + "phone"))
    sessions = [dict(id=f"{stage}-s{i}", mother_sha256=pin(f"{stage}-s{i}"), samples=3600*16000) for i in range(hours)]
    grid = [dict(max_gap_samples=3200, cooldown_samples=800), dict(max_gap_samples=3600, cooldown_samples=800)]
    plan = dict(stage=stage, packs={k: pin(k) for k in g5.TARGETS}, phrases=rows, sessions=sessions)
    if stage == "calibration":
        plan["grid"] = grid
    else:
        plan["calibration_lock_sha256"] = g5.digest(cal_lock)
    replays = {k: [dict(parameters=point,
                        phrases={q["id"]: ([1350] if q["condition"] == k else []) for q in rows},
                        sessions={s["id"]: 0 for s in sessions}) for point in (grid if stage == "calibration" else grid[:1])]
               for k in g5.TARGETS}
    receipt = dict(stage=stage, design_sha256=g5.digest(plan), packs=plan["packs"], audio=audio, replays=replays,
                   rate_assessment={k: dict(model="independent_constant_rate", review_sha256=pin("sampling")) for k in g5.TARGETS})
    return plan, receipt


class TestG5(unittest.TestCase):
    def setUp(self):
        self.c, self.a = fixture("calibration")
        self.lock = g5.calibrate(self.c, self.a)
        self.p, self.r = fixture("locked", self.lock)

    def evaluate(self):
        return g5.locked(self.p, self.r, self.c, self.a)

    def test_zero_and_one_events(self):
        result = self.evaluate()
        self.assertEqual(result["comparison"], "no_difference_established")
        self.assertAlmostEqual(result["candidates"]["MERO"]["applicable_upper_rate_per_hour"], .09222199, places=7)
        self.r["replays"]["MERO"][0]["sessions"]["locked-s0"] = 1
        result = self.evaluate()
        self.assertEqual(result["comparison"], "only_VOSEN")
        self.assertAlmostEqual(result["candidates"]["MERO"]["applicable_upper_rate_per_hour"], .13929, places=4)

    def test_no_point_no_locked_scoring(self):
        for record in self.a["replays"]["MERO"]:
            record["sessions"]["calibration-s0"] = 3
        self.assertFalse(g5.calibrate(self.c, self.a)["ready"])
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_failed_generation_and_unknown_share_planned_denominator(self):
        row = self.p["phrases"][0]["id"]
        self.r["audio"][row] = {"generation": "failed"}
        for k in g5.TARGETS:
            self.r["replays"][k][0]["phrases"][row] = None
        row2 = self.p["phrases"][1]["id"]
        self.r["audio"][row2]["acoustic_id"] = "UNKNOWN"
        result = self.evaluate()["candidates"]["MERO"]
        self.assertEqual(result["counts_by_condition"]["MERO"]["planned"], 96)
        self.assertEqual(result["counts_by_condition"]["MERO"]["supported_triggered"], 94)
        self.assertEqual(result["counts_by_condition"]["MERO"]["triggered"], 95)

    def test_locked_input_and_clock(self):
        self.r["replays"]["VOSEN"][0]["parameters"] = self.c["grid"][1]
        with self.assertRaises(ValueError):
            self.evaluate()
        self.r["replays"]["VOSEN"][0]["parameters"] = self.c["grid"][0]
        self.r["replays"]["MERO"][0]["phrases"][self.p["phrases"][0]["id"]] = [3000]
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_cross_and_near_preserve_target_denominator(self):
        record = self.r["replays"]["MERO"][0]
        for condition in ("VOZEN", "VOSEN"):
            hit = [q["id"] for q in self.p["phrases"] if q["condition"] == condition][:5]
            for i in hit:
                record["phrases"][i] = [1600]
        self.assertEqual(self.evaluate()["candidates"]["MERO"]["verdict"], "failed")

    def test_session_independence_and_family_bootstrap(self):
        self.r["rate_assessment"]["MERO"]["model"] = "undetermined"
        self.assertEqual(self.evaluate()["comparison"], "insufficient")
        # One whole family has eight correlated failures. Resampling pairs separately yields a different interval.
        left = {(i, j): int(i == 0) for i in range(12) for j in range(8)}
        right = dict.fromkeys(left, 0)
        ci = g5.paired_interval(left, right)
        self.assertEqual(ci["lower_95"], 0)
        self.assertEqual(ci["upper_95"], .25)

    def test_cluster_adjusted_bound_binds_session_series(self):
        self.p["rate_method_sha256"] = pin("preregistered independent-session estimator")
        self.r["design_sha256"] = g5.digest(self.p)
        k = "MERO"
        interval = {"model_pack_sha256": self.p["packs"][k], "hours": 40, "lower_tail_alpha": .025,
                    "model_method_sha256": self.p["rate_method_sha256"],
                    "session_counts_sha256": g5.digest(self.r["replays"][k][0]["sessions"]),
                    "upper_rate_per_hour": .12}
        self.r["rate_assessment"][k] = {"model": "session_adjusted", "review_sha256": pin("review"),
                                        "interval": interval, "interval_receipt_sha256": g5.digest(interval)}
        self.assertEqual(self.evaluate()["candidates"][k]["verdict"], "failed")
        self.r["replays"][k][0]["sessions"]["locked-s0"] = 1
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_ordered_ties_and_audio_leakage(self):
        self.assertEqual(self.lock["working_points"]["MERO"]["max_gap_samples"], self.c["grid"][0]["max_gap_samples"])
        locked_id = self.p["phrases"][0]["id"]
        cal_id = self.c["phrases"][0]["id"]
        self.r["audio"][locked_id]["pcm_sha256"] = self.a["audio"][cal_id]["pcm_sha256"]
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_duplicate_universe_and_mothers(self):
        self.p["sessions"][1]["mother_sha256"] = self.p["sessions"][0]["mother_sha256"]
        self.r["design_sha256"] = g5.digest(self.p)
        with self.assertRaises(ValueError):
            self.evaluate()

if __name__ == "__main__":
    unittest.main()
