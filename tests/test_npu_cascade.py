import subprocess
import json
import tempfile
import unittest
from pathlib import Path

from tools.codex_assets.iford_fsmn import checked, FRAMES, SAMPLES
from tools.codex_assets.iford_compare import check_scores, compare_images
from tools.codex_assets.iford_cascade import mixed_probes, repeat_probes, select_cases, student_graph


class CascadeTests(unittest.TestCase):
    def test_threshold_presets_fail_before_loading_models(self):
        import contextlib
        import io
        from tools.codex_assets.iford_cascade import main
        flags = ["--package","unused","--lib","unused","--image","unused","--dry-run",
                 "--thresholds","60","53","60","50","--also-thresholds"]
        for values in ("60 53 60 50", "55 49 55 50", "55 50 101 50", "55 50 55"):
            with self.subTest(values=values), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as failure:
                    main(flags + values.split())
                self.assertEqual(failure.exception.code, 2)

    def test_s02_rejects_reordered_cache(self):
        from unittest.mock import Mock
        from tools.codex_assets.iford_stream_s02 import check_ports, CACHE
        m = Mock()
        m.get_input_details.return_value = [dict(name="features",shape=(1,1,10,400))]+[
            dict(name="state"+str(i),shape=CACHE) for i in range(4)]
        m.get_output_details.return_value = [dict(name="logits",shape=(1,1,10,2601))]+[
            dict(name="next"+str(i),shape=CACHE) for i in range(4)]
        check_ports(m)
        ports = m.get_output_details.return_value
        ports[1], ports[3] = ports[3], ports[1]
        with self.assertRaises(ValueError):
            check_ports(m)

    def test_risk_routing(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp)/"risk"
            subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                            "-DIFORD_K2_RISK_TRIAL", "-DIFORD_K2_REPEAT_TRIAL",
                            "-I"+str(root/"src"), "-I"+str(root/"include"),
                            str(root/"tests/iford_ablation_test.c"), "-lm", "-o", str(binary)], check=True)
            subprocess.run([str(binary)], check=True)

    def test_stream_continuity(self):
        try:
            import numpy as np
            import onnxruntime
            import onnx
        except ImportError:
            self.skipTest("requires ONNX runtime")
        from tools.codex_assets import iford_stream as stream
        rng = np.random.default_rng(16)
        offset = 88+390474*4+2601*140+4+2601*12
        raw = bytearray(offset+700*4)
        np.frombuffer(raw, "<f4", 390474, 88)[:] = rng.normal(0, .06, 390474)
        np.frombuffer(raw, "<f4", 700, offset)[:] = .03
        x = rng.normal(size=(93, 400)).astype("float32")
        reference = stream.npu_ptq.session(stream.model.export(raw))
        for chunk in (4, 20):
            runner = stream.npu_ptq.session(stream.model.export(raw, chunk=chunk))
            y, _ = stream.replay(runner, reference, x, chunk)
            self.assertEqual(y.shape, (93, 2601))
            self.assertGreater(np.ptp(y[:, 0]), .001)
            z, _ = stream.replay(runner, reference, x[:7], chunk)
            np.testing.assert_allclose(y[:7], z, atol=1e-5)
        for size in (0, 81):
            with self.assertRaises(ValueError):
                stream.model.export(raw, chunk=size)

    def test_independent_stages(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp)/"stage"
            subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                            "-I"+str(root/"src"), "-I"+str(root/"include"),
                            str(root/"tests/iford_ablation_test.c"), "-lm", "-o", str(binary)], check=True)
            subprocess.run([str(binary)], check=True)

    def test_repeat_probes_use_one_copy_and_only_second_word(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional torch")
        pcm = torch.full((1600,), 1000, dtype=torch.int16).numpy().tobytes()
        source = [("full", 2, pcm), ("original", 2, pcm), ("full", 1, pcm), ("noise", 2, pcm)]
        result = list(repeat_probes(source))
        self.assertEqual([len(p) for _, _, p in result], [2*round(160000/n) for n in (92,100,112)])
        self.assertNotEqual(result[1][2], pcm)
        self.assertTrue(all(k==2 for _, k, _ in result))
        with self.assertRaises(ValueError):
            list(repeat_probes([("original", 2, bytes(1600))]))

    def test_wide_graph_is_host_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"dense").mkdir()
            (root/"dense/ptq.json").write_text("{}")
            for width in (128, 192):
                (root/"pair.json").write_text(json.dumps(
                    dict(recipe=dict(channels=width, width=1, strategy="fsmn"))))
                with self.assertRaisesRegex(ValueError, "expected FSMN student"):
                    student_graph(root)
            (root/"pair.json").write_text(json.dumps(dict(recipe=dict(channels=64, width=1))))
            with self.assertRaisesRegex(ValueError, "wide host"):
                student_graph(root, capacity=True)

    def test_mixed_replay(self):
        try:
            import torch
        except ImportError:
            self.skipTest("optional torch")
        pcm = torch.arange(-800, 800, dtype=torch.int16).numpy().tobytes()
        rows = [("sample", 2, pcm), ("sample_tail_250", 2, pcm)]
        before = torch.get_rng_state()
        result = list(mixed_probes(rows))
        self.assertEqual(result, list(mixed_probes(rows)))
        self.assertTrue(torch.equal(before, torch.get_rng_state()))
        self.assertEqual([(name, label, len(raw)) for name, label, raw in result],
                         [(f"mixed{rate}_sample", 2, 2*round(160000/rate)) for rate in (94, 106)])

    def test_cases(self):
        self.assertEqual(select_cases(["a", "b"], [1, 0]), ["b", "a"])
        for indices in ([], [-1], [1], [0, 0]):
            with self.assertRaises(ValueError):
                select_cases(["a"], indices)

    def test_paired_images(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = [Path(tmp)/name for name in ("base", "student")]
            for i, path in enumerate(paths):
                events = [1]*i
                row = dict(name="mock", pcm="same", label=1, baseline=events, events=events,
                           hit_blocks=[1]*i, confirm_blocks=[], calls=[], confidence=[.9]*i)
                metrics = dict(hits=[i,0], positives=[1,0], false_events=0, negatives=0)
                doc = dict(first="S02", first_sha256=str(i)*64, image="fsmn", rows=[row],
                           checks=0, thresholds=[60,53,60,50], strict=False, suite="all", cases=[534],
                           baseline=metrics, cascade=metrics,
                           delta=dict(lost=[], recovered=[], new_false=[], removed_false=[]))
                path.write_text(json.dumps(doc))
            result = compare_images(paths, "fsmn")
            self.assertEqual(result["changes"]["recovered"], [534])
            paths[1].write_text(json.dumps(dict(doc, image="adapted")))
            with self.assertRaises(ValueError):
                compare_images(paths, "fsmn", "adapted")
            paths[0].write_text(json.dumps(doc))
            self.assertEqual(compare_images(paths, "fsmn", "adapted")["changes"]["lost"], [])
            with self.assertRaises(ValueError):
                compare_images(paths, "fsmn", "wrong")
            paths[0].write_text(json.dumps(dict(doc,first_sha256="0"*64)))
            for key, value in (("first_sha256","0"*64), ("strict",True), ("cases",[1]),
                               ("thresholds",[60,50,60,50]), ("first","QDQ")):
                paths[1].write_text(json.dumps(dict(doc, **{key:value})))
                with self.assertRaises(ValueError):
                    compare_images(paths, "fsmn")
            for i, kind in enumerate(("student-FP32","student-QDQ")):
                host = dict(doc, first=kind, student_sha256=str(i)*64, classes=6,
                            library_sha256="a"*64)
                del host["first_sha256"]
                paths[i].write_text(json.dumps(host))
            self.assertEqual(compare_images(paths, "fsmn", students=True)["changes"]["lost"], [])
            paths[1].write_text(json.dumps(dict(host, library_sha256="b"*64)))
            with self.assertRaises(ValueError):
                compare_images(paths, "fsmn", students=True)

    def test_stage_thresholds(self):
        row = dict(events=[1,2], hit_blocks=[4,18], confirm_blocks=[18],
                   confidence=[.6,.8])
        doc = dict(rows=[row], thresholds=[60,50,60,80])
        self.assertEqual(check_scores(doc)["events_by_stage_word"], [1,0,0,1])
        for scores in ([.59,.8], [.6,.79], [.6,float("nan")], [.6], [1.01,.8]):
            row["confidence"] = scores
            with self.assertRaises(ValueError):
                check_scores(doc)

    def test_window_contract(self):
        self.assertEqual(SAMPLES, 720 + (FRAMES - 1) * 480)
        self.assertEqual(SAMPLES, 38640)
        with self.assertRaises(ValueError):
            checked(Path(__file__), "0" * 64)

    def test_stream(self):
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(__file__).with_name("iford_cascade_test.c")
            binary = Path(tmp) / "stream"
            subprocess.run(["cc", "-std=c11", "-Wall", "-Wextra", "-Werror",
                            str(source), "-o", str(binary)], check=True)
            subprocess.run([str(binary)], check=True)
