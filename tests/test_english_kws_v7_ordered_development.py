"""Synthetic orchestration checks; no source, encoder, optimizer or real data."""
from __future__ import annotations

from collections import Counter
from contextlib import redirect_stdout
import copy
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


SOURCE = Path(__file__).resolve().parents[1] / "research/english_kws_v7/ordered_posterior"
sys.path.insert(0, str(SOURCE))
SPEC = importlib.util.spec_from_file_location("ordered_development_runner_test", SOURCE / "run_development.py")
runner = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(runner)


def fixture():
    rows = []
    fast = "coqui-fastpitch-vctk-hifigan-v2"
    paddle = runner.PADDLE_ENGINE
    def add(cohort, parent, engine, label, original=None):
        index = len(rows)
        rows.append({"id": f"synthetic-{index}", "parent": parent, "engine": engine,
                     "original_engine": original or engine, "cohort": cohort, "label": label,
                     "pcm_sha256": f"{index:064x}", "access_scope": "opened_development",
                     "baseline": {"raw": label, "prediction": label if label in runner.NAMES else "OTHER"}})
    for i in range(909):
        engine = fast if i < 372 else paddle if i < 556 else "synthetic-other-engine"
        original = runner.PADDLE_ALIAS if engine == paddle else engine
        add("legacy", f"old-{i % 54:02d}", engine, runner.CLASSES[i % 13], original)
    for person in range(6):
        partial = "PARTIAL_M" if person % 2 == 0 else "PARTIAL_V"
        for engine in (fast, paddle):
            for label in runner.NAMES + ("HEY", partial, "OPEN_HEY", "OPEN_PLAIN"):
                add("opened144", f"opened-{person}", engine, label)
    for person in range(6):
        for label in runner.NAMES + ("HEY", "PARTIAL_M", "OPEN_HEY", "OPEN_PLAIN"):
            add("r40_report_only", f"report-{person}", fast if person % 2 == 0 else paddle, label)
    splits = []
    for number, parent in enumerate(sorted({r["parent"] for r in rows[909:1053]}), 1):
        splits.append(dict(name=f"person-{number:02d}", kind="parent",
                           train=[i for i in range(1053) if rows[i]["parent"] != parent],
                           test=[i for i in range(909, 1053) if rows[i]["parent"] == parent]))
    for alias, engine in (("fastpitch", fast), ("paddle", paddle)):
        test = [i for i in range(909, 1053) if rows[i]["engine"] == engine]
        blocked = {rows[i]["parent"] for i in test}
        train = [i for i in range(1053) if rows[i]["engine"] != engine and rows[i]["parent"] not in blocked]
        splits.append(dict(name="engine-" + alias, kind="engine_and_parent", train=train, test=test))
    splits.append(dict(name="full1053-r40", kind="opened_report_only", train=list(range(1053)), test=list(range(1053, 1125))))
    plan = {"splits": splits, "snapshot": {"sha256": "a" * 64},
            "feature_contract": {"vocabulary_sha256": runner.VOCABULARY_SHA256},
            "cuts": {"posterior_at_least": .5, "gap_strictly_above": .15}}
    return rows, splits, plan


class DecisionsAndStatistics(unittest.TestCase):
    def test_posterior_floor_is_inclusive(self):
        p = np.full((2, 13), .5 / 12)
        p[0, 0] = .5
        p[1, 0] = np.nextafter(.5, 0.)
        p[1, 1] += .5 - p[1, 0]
        self.assertEqual([r["prediction"] for r in runner.decisions(p)], ["MERO", "OTHER"])

    def test_gap_is_strict_at_machine_boundary(self):
        p = np.full((1, 13), .05 / 11)
        p[0, 0], p[0, 1] = .55, .4
        gap = float(p[0, 0] - p[0, 1])
        with patch.object(runner, "GAP_CUT", gap):
            self.assertEqual(runner.decisions(p)[0]["prediction"], "OTHER")
        self.assertEqual(runner.decisions(p)[0]["prediction"], "MERO")
        p[0, 1] = np.nextafter(.4, np.inf)
        self.assertEqual(runner.decisions(p)[0]["prediction"], "OTHER")

    def test_control_tie_and_invalid_simplex(self):
        p = np.zeros((2, 13))
        p[0, 8] = 1.
        p[1, :2] = .5
        self.assertEqual([r["prediction"] for r in runner.decisions(p)], ["OTHER", "OTHER"])
        for bad in (np.full((1, 13), np.nan), np.full((1, 13), .1), np.zeros((1, 12))):
            with self.assertRaises(ValueError):
                runner.decisions(bad)

    def test_weighted_class_then_parent_mass(self):
        rows = []
        for label in runner.CLASSES:
            rows.extend([dict(label=label, parent="a")] * 3 + [dict(label=label, parent="b")])
        weights = runner.sample_weights(rows, list(range(len(rows))))
        for label in runner.CLASSES:
            for parent in ("a", "b"):
                self.assertAlmostEqual(sum(w for r, w in zip(rows, weights) if r == dict(label=label, parent=parent)), 1 / 26)
        with self.assertRaises(ValueError):
            runner.sample_weights(rows, list(range(len(rows) - 4)))

    def test_baseline_raw_diagnostic_is_not_class_argmax(self):
        rows = [dict(label="MERO", engine="e", parent="p")]
        out = [dict(raw="MERO", prediction="MERO")]
        new = runner.metrics(rows, out)
        old = runner.metrics(rows, out, raw_definition="r35_family_readout")
        self.assertEqual(new["own_total"], old["own_total"])
        self.assertIn("raw_13_class_correct", new)
        self.assertNotIn("raw_13_class_correct", old)
        self.assertEqual(old["raw_family_readout_named_matches"], 1)

    def test_all_absolute_and_relative_progress_checks(self):
        rows, _, _ = fixture()
        primary = rows[909:1053]
        candidate = runner.metrics(primary, [r["baseline"] for r in primary])
        baseline = copy.deepcopy(candidate)
        baseline["wrong_named_acceptances"] = 1
        self.assertTrue(all(runner.development_checks(candidate, baseline).values()))
        candidate["own_supported"]["VOSEN"] = 9
        first = next(iter(candidate["by_engine"].values()))
        first["own_supported"]["VOSEN"] = 3
        checks = runner.development_checks(candidate, baseline)
        self.assertFalse(checks["each_name_at_least_10_of_12"])
        self.assertFalse(checks["each_engine_name_at_least_4_of_6"])


class SplitIsolation(unittest.TestCase):
    def test_complete_nine_splits(self):
        rows, splits, _ = fixture()
        runner.verify_splits(rows, splits)
        self.assertEqual([len(s["train"]) for s in splits], [1029] * 6 + [537, 725, 1053])

    def test_reject_changed_denominator_or_engine_person_leak(self):
        rows, splits, _ = fixture()
        for mutate in (
            lambda s: s[0]["test"].pop(),
            lambda s: s[6]["train"].append(909 + 12),
            lambda s: s[8]["train"].append(1053),
            lambda s: s[1].update(copy.deepcopy(s[0])),
            lambda s: s[0]["train"].__setitem__(0, False),
        ):
            changed = copy.deepcopy(splits)
            mutate(changed)
            with self.assertRaises(ValueError):
                runner.verify_splits(rows, changed)

    def test_reject_parent_pcm_and_engine_alias_leak(self):
        original, splits, _ = fixture()
        for mutate in (
            lambda r: r[1053].update(parent=r[0]["parent"]),
            lambda r: r[909].update(pcm_sha256=r[0]["pcm_sha256"]),
            lambda r: r[372].update(engine=runner.PADDLE_ALIAS),
        ):
            rows = copy.deepcopy(original)
            mutate(rows)
            with self.assertRaises(ValueError):
                runner.verify_splits(rows, splits)


class ExecutionAndReplay(unittest.TestCase):
    def prepare(self, directory):
        rows, splits, plan = fixture()
        path = Path(directory) / "PLAN.json"
        path.write_text(json.dumps(plan))
        arrays = [np.full((5, 2), .5) for _ in rows]
        return rows, arrays, plan, path, Path(directory) / "result"

    def stubs(self, rows, arrays, fail_at=None):
        calls = []
        def fake_fit(sequences, labels, weights, **kwargs):
            calls.append(len(sequences))
            self.assertTrue(all(isinstance(x, np.ndarray) for x in sequences))
            self.assertEqual(set(kwargs), {"class_count", "state_count", "batch_size"})
            self.assertEqual(kwargs, dict(class_count=13, state_count=5, batch_size=32))
            self.assertEqual(len(labels), len(weights))
            self.assertAlmostEqual(float(weights.sum()), 1.)
            return SimpleNamespace(model=None if len(calls) == fail_at else {"stub": True},
                                   report={"synthetic_stub_only": True, "fits": 0})
        def save_stub(model, path):
            with Path(path).open("xb") as stream:
                np.savez(stream, marker=np.array([1]))
        def predict_stub(model, values):
            return np.full((len(values), 13), 1 / 13), np.zeros((len(values), 13))
        return calls, patch.multiple(runner, load_inputs=lambda *args: (rows, arrays),
                                    fit=fake_fit, save_model=save_stub, load_model=lambda *args: {"stub": True},
                                    predict_values=predict_stub)

    def test_scientific_failure_still_executes_all_nine_and_cold(self):
        with tempfile.TemporaryDirectory() as directory:
            rows, arrays, plan, path, output = self.prepare(directory)
            calls, stubs = self.stubs(rows, arrays)
            with stubs, redirect_stdout(io.StringIO()):
                runner.execute(plan, path, output, runner.digest(path))
                complete = runner.read(output / "COMPLETED.json")
                self.assertEqual(calls, [1029] * 6 + [537, 725, 1053])
                self.assertEqual(complete["actual_fits"], 9)
                self.assertFalse(complete["development_progress"])
                self.assertFalse(complete["formal_G1"])
                returned = runner.read(output / "person-01/RETURNED.json")
                self.assertEqual(returned["model_binding"]["input_vocabulary_sha256"], runner.VOCABULARY_SHA256)
                with patch.object(runner.os, "getpid", return_value=os.getpid() + 1):
                    runner.cold(plan, path, output)
                cold = runner.read(output / "COLD_REPLAY.json")
                self.assertEqual(cold["fits"], 0)
                self.assertEqual(len(cold["reports"]), 9)

    def test_numeric_failure_is_saved_and_stops_without_retry(self):
        with tempfile.TemporaryDirectory() as directory:
            rows, arrays, plan, path, output = self.prepare(directory)
            calls, stubs = self.stubs(rows, arrays, fail_at=3)
            with stubs, redirect_stdout(io.StringIO()), self.assertRaises(ValueError):
                runner.execute(plan, path, output, runner.digest(path))
            self.assertEqual(len(calls), 3)
            self.assertTrue((output / "person-03/FIT_RETURNED.json").is_file())
            self.assertFalse((output / "person-04").exists())
            self.assertFalse((output / "COMPLETED.json").exists())
            self.assertEqual(runner.read(output / "FAILED.json")["completed_fit_returns"], 3)

    def test_cold_rejects_tampering_and_same_process(self):
        with tempfile.TemporaryDirectory() as directory:
            rows, arrays, plan, path, output = self.prepare(directory)
            calls, stubs = self.stubs(rows, arrays)
            with stubs, redirect_stdout(io.StringIO()):
                runner.execute(plan, path, output, runner.digest(path))
                with self.assertRaisesRegex(ValueError, "fresh process"):
                    runner.cold(plan, path, output)
                target = output / "person-01/PREDICTIONS.npz"
                with target.open("ab") as stream:
                    stream.write(b"tamper")
                with patch.object(runner.os, "getpid", return_value=os.getpid() + 1):
                    with self.assertRaisesRegex(ValueError, "first-return identity"):
                        runner.cold(plan, path, output)
            self.assertEqual(len(calls), 9)


if __name__ == "__main__":
    unittest.main()
