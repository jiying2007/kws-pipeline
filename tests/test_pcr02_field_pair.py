"""Synthetic protocol and bounded PCM input tests, no vendor engine."""
import hashlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch
import wave

from tools.codex_assets import pcr02_field_pair as field


class FieldPair(unittest.TestCase):
    def test_tagged_holdout_preserves_opposite_changes(self):
        cases = {k: ("human_clip", int(k != "c"), None, 640) for k in "abc"}
        speakers = {k: "alias-" + k for k in cases}
        rows = [dict(pcm_sha256=k, tag=t) for k, t in zip(cases, ("standard", "accented", "rare"))]
        tags = field.holdout_tags(cases, map(json.dumps, rows))
        r1, ref = dict(a=[1], b=[], c=[2]), dict(a=[], b=[1], c=[])
        report = field.tagged_results(cases, speakers, tags, r1, ref)
        self.assertEqual([g["tag"] for g in report], ["accented", "rare", "standard"])
        self.assertEqual([g["by_speaker"]["paired"][0]["mean_delta"] for g in report], [-1, -1, 1])
        self.assertNotIn("alias-", json.dumps(report))
        self.assertNotIn("events_per_hour", json.dumps(report))
        self.assertNotIn("qivw", json.dumps(field.tagged_results(cases, speakers, tags, r1)))
        digest = field.cohort_digest(cases, speakers, tags=tags)
        self.assertNotEqual(digest, field.cohort_digest(cases, speakers, tags=dict(tags, c="unknown")))
        for bad in (rows[:-1], rows + rows[:1], rows + [dict(rows[0], pcm_sha256="train")],
                    [dict(rows[0], tag="rare"), *rows[1:]], [*rows[:2], dict(rows[2], tag="accented")]):
            with self.assertRaises(ValueError):
                field.holdout_tags(cases, map(json.dumps, bad))
        with self.assertRaises(ValueError):
            field.holdout_tags(dict(cases, a=("development", 1, None, 640)), map(json.dumps, rows))

    def test_tagged_cli_uses_only_held_audio(self):
        manifest, split, tags = (self.root / name for name in ("manifest", "split", "tags"))
        self.path = self.root / "train.wav"
        self.pcm = bytes(1280)
        self.make_audio(16000)
        train = hashlib.sha256(self.pcm).hexdigest()
        rows = [dict(self.row, kind="human_clip", label=2),
                dict(self.row, kind="human_clip", wav="train.wav", pcm_sha256=train)]
        manifest.write_text("\n".join(map(json.dumps, rows)))
        split.write_text("\n".join(json.dumps(dict(pcm_sha256=k, source_sha256=k,
                                                  speaker="alias-" + role, split=role))
                                   for k, role in [(train, "train"), (self.key, "holdout")]))
        tags.write_text(json.dumps(dict(pcm_sha256=self.key, tag="accented")))
        args = ["field", "--root", str(self.root), "--manifest", str(manifest),
                "--speaker-split", str(split), "--holdout-tags", str(tags)]
        def run(*flags):
            with patch("sys.argv", args + list(flags)), patch("sys.stdout", new_callable=io.StringIO) as out:
                field.main()
            return json.loads(out.getvalue())
        dry = run("--dry-run")
        self.assertEqual(dry["files"], 1)
        plan = run("--plan")
        self.assertNotIn("accented", json.dumps(plan))
        with patch.object(field, "replay", return_value=([2], ("a"*64, "b"*64))) as replay:
            report = run("--candidate-only", "--replay", str(self.path))
        replay.assert_called_once()
        self.assertEqual(report["cohort_sha256"], dry["cohort_sha256"])
        self.assertEqual(report["holdout_by_tag"][0]["by_speaker"]["r1"][0]["mean"], 1)
        self.assertNotIn("alias-", json.dumps(report))

    def test_paired_speakers_keep_individual_regressions_visible(self):
        cases = {i: ("human_clip", int(i < 4), None, 640) for i in range(6)}
        speakers = {0: "a", 1: "a", 2: "a", 3: "b", 4: "a", 5: "b"}
        candidate = {0: [1], 1: [1], 2: [1], 3: [1, 1], 4: [], 5: [2]}
        reference = {0: [], 1: [2], 2: [1], 3: [1], 4: [1], 5: []}
        neg, pos = field.paired_speakers(cases, speakers, candidate, reference)
        self.assertEqual((pos["r1_only"], pos["qivw_only"]), (2, 1))
        self.assertEqual((pos["speakers_improved"], pos["speakers_regressed"]), (1, 1))
        self.assertAlmostEqual(pos["mean_delta"], -1/6)
        self.assertEqual(pos["worst_delta"], -1)
        self.assertEqual(neg["metric"], "no_trigger")
        self.assertEqual(neg["mean_delta"], 0)
        self.assertEqual(neg["speakers_regressed"], 1)

    def test_stream_windows_clip_grace_and_count_each_callback_once(self):
        targets = [(1, 640, 1280), (2, 1920, 2880)]
        hits, extras, overlap = field.match_stream(targets, [1, 2, 1, 1, 1, 2, 2],
                                                   [640, 1280, 1920, 1920, 2560, 7680, 8320], 8320)
        self.assertEqual(overlap, {"previous_only": 1})
        self.assertEqual(field.match_stream([(2, 0, 640), (2, 640, 1280)],
                                            [2, 1], [1280, 1280], 1280)[2], {"both": 1, "neither": 1})
        self.assertEqual(hits, {0: 1920, 1: 7680})
        self.assertEqual(extras, {"outside": 2, "wrong_word": 2, "duplicate": 1})
        with self.assertRaises(ValueError):
            field.match_stream(targets, [1], [639], 8320)

    def test_stream_manifest_rejects_bad_windows_and_separates_protocols(self):
        row = dict(wav="test.wav", pcm_sha256=self.key, kind="development_stream",
                   targets=[[1, 0, 800], [2, 800, 1600]])
        def read(**change):
            return field.inputs(self.root, [json.dumps(dict(row, **change))], mixed=True)
        with self.assertRaises(ValueError):
            field.inputs(self.root, [json.dumps(row)])
        for targets in ([], [[True, 0, 1]], [[1, 1, 1]], [[1, 0, 999999]],
                        [[1, 0, 800], [2, 799, 3000]], [[1, 0]], [[0, 0, 100]]):
            with self.assertRaises(ValueError):
                read(targets=targets)
        with self.assertRaises(ValueError):
            read(kind="natural_negative")
        self.assertNotEqual(field.cohort_digest(read()), field.cohort_digest(read(targets=[[1, 0, 801]])))

    def test_stream_reference_and_blind_plan(self):
        manifest, reference = self.root/"manifest", self.root/"ref"
        row = dict(wav="test.wav", pcm_sha256=self.key, kind="development_stream",
                   targets=[[1, 0, 900], [2, 1280, 1920], [1, 8500, 9600]])
        manifest.write_text(json.dumps(row))
        plan = field.delivery_identity(self.key, len(self.pcm)//2, True)
        reference.write_text(json.dumps(dict(plan, completed=True, slots=[1, 0], delivery_samples=[1280, 1920])))
        args = ["field", "--root", str(self.root), "--manifest", str(manifest),
                "--mixed", "--delivery", "--feed-only"]
        def invoke(extra):
            with patch("sys.argv", args + extra), patch("sys.stdout", new_callable=io.StringIO) as out, \
                    patch.object(field, "replay", return_value=(([1, 1], [640, 9600]), ("a"*64, "b"*64))):
                field.main()
            return json.loads(out.getvalue())
        self.assertEqual(invoke(["--plan"]), plan)
        args.extend(["--replay", str(self.path)])
        only = invoke(["--candidate-only"])["results"][0]
        self.assertNotIn("qivw", only["extras"])
        self.assertNotIn("pairs", only["by_word"]["1"])
        groups = invoke(["--reference", str(reference)])["results"][0]["by_word"]
        self.assertEqual(groups["1"]["pairs"], dict(both=1, r1_only=1, qivw_only=0, neither=0,
                                                     median_r1_minus_qivw_ms=-40))
        self.assertEqual(groups["1"]["clipped"], 1)
        self.assertEqual(groups["2"]["pairs"]["qivw_only"], 1)
        self.assertEqual(groups["1"]["single_pairs"], dict(both=1, r1_only=1, qivw_only=0, neither=0))

    def test_strict_stream_rejects_wrong_before_correct_and_later_duplicate(self):
        targets = [(1, 0, 640), (2, 1280, 1920), (1, 3200, 3840)]
        cases = {self.key: ("development_stream", targets, self.path, 9600)}
        candidate = {self.key: [2, 1, 2, 2, 1, 2]}
        observed = {self.key: [640, 640, 1920, 1920, 3840, 9600]}
        reference = {self.key: [1, 2, 1]}
        expected = {self.key: [640, 1920, 3840]}
        result, = field.mixed_summary(cases, candidate, observed, reference, expected)
        first, second = result["by_word"][1], result["by_word"][2]
        self.assertEqual(first["r1"]["hits"], 2)
        self.assertEqual(first["r1"]["single_hits"], 1)
        self.assertEqual(first["single_pairs"], dict(both=1, r1_only=0, qivw_only=1, neither=0))
        self.assertEqual(second["r1"]["hits"], 1)
        self.assertEqual(second["r1"]["single_hits"], 0)
        self.assertEqual(second["single_pairs"], dict(both=0, r1_only=0, qivw_only=1, neither=0))
        self.assertEqual(result["extras"]["r1"], {"wrong_word": 1, "duplicate": 1, "outside": 1})

    def test_join_preserves_clip_boundaries_without_reset(self):
        from tools.codex_assets.pcr02_r1_room_pack import joined
        targets, waves = joined([(0, b"ab"), (2, b"cdef"), (1, b"gh")], 300)
        self.assertEqual(targets, [[2, 4801, 4803], [1, 9603, 9604]])
        self.assertEqual(waves, [b"ab"+bytes(9600)+b"cdef"+bytes(9600)+b"gh"+bytes(9600)])

    def test_cohort_digest_binds_evaluation_not_paths_or_aliases(self):
        cases = {"a": ("development", 1, Path("local"), 640),
                 "b": ("development", 2, Path("other"), 1280)}
        speakers = {"a": "one", "b": "two"}
        marks = {"a": 320, "b": 900}
        base = field.cohort_digest(cases, speakers, marks)
        moved = {k: (kind, label, None, n) for k, (kind, label, _, n) in reversed(list(cases.items()))}
        self.assertEqual(base, field.cohort_digest(moved, {"a": "x", "b": "y"}, marks))
        self.assertNotEqual(base, field.cohort_digest(cases, {"a": "one", "b": "one"}, marks))
        self.assertNotEqual(base, field.cohort_digest(cases, speakers, dict(marks, a=321)))
        for row in (("human_clip", 1, None, 640), ("development", 2, None, 640),
                    ("development", 1, None, 641)):
            self.assertNotEqual(base, field.cohort_digest(dict(cases, a=row), speakers, marks))

    def test_replay_stats_reject_malformed_and_duplicate_ids(self):
        from tools.codex_assets.pcr02_arm_replay import identity
        stats = b"bytes=1280 events=0 model=" + b"a"*64 + b" pack=" + b"b"*64
        expected = identity(SimpleNamespace(stderr=stats))
        self.assertEqual(field.check_identity(expected, None), ("a"*64, "b"*64))
        for line in (stats + b" model=x", stats + b" pack=" + b"b"*64,
                     stats + b"!", stats.replace(b"model=", b"wrong-model=")):
            with self.assertRaises(ValueError):
                identity(SimpleNamespace(stderr=line))
        for changed in (("0"*64, expected[1]), (expected[0], "0"*64)):
            with self.assertRaises(ValueError):
                field.check_identity(changed, expected)

    def test_synthetic_feed_only_reference_report(self):
        n = len(self.pcm)//2
        manifest = self.root/"manifest"
        reference = self.root/"reference"
        manifest.write_text(json.dumps(self.row))
        row = dict(field.delivery_identity(self.key, n, True), completed=True,
                   slots=[0], delivery_samples=[640])
        reference.write_text(json.dumps(row))
        args = ["field", "--root", str(self.root), "--manifest", str(manifest),
                "--delivery", "--feed-only", "--reference", str(reference),
                "--replay", str(self.path), "--expect-model", "a"*64, "--expect-pack", "b"*64]
        with patch("sys.argv", args), patch("sys.stdout", new_callable=io.StringIO) as out, \
                patch.object(field, "replay", return_value=(([], []), ("a"*64, "b"*64))):
            field.main()
        report = json.loads(out.getvalue())
        self.assertTrue(report["identity_pinned"])
        self.assertEqual(report["protocol"], row["protocol"])
        self.assertEqual(report["reference_events_sha256"], field.evidence_digest([{self.key: [2]}, {self.key: [640]}]))
        self.assertEqual(report["candidate_events_sha256"], field.evidence_digest([{self.key: []}, {self.key: []}]))
        self.assertNotIn(self.key, out.getvalue())
        self.assertNotIn(str(self.root), out.getvalue())

    def test_speaker_holdout_and_macro(self):
        keys = [str(i)*64 for i in range(6)]
        cases = {k: ("human_clip", int(i < 4), None, 640) for i, k in enumerate(keys)}
        rows = [dict(pcm_sha256=k, source_sha256=k, speaker=s, split="train" if not i else "holdout")
                for i, (k, s) in enumerate(zip(keys, ["tr", "a", "a", "b", "a", "b"]))]
        def read(items):
            return field.held_speakers(cases, map(json.dumps, items))
        held = read(rows)
        self.assertEqual(set(held), set(keys[1:]))
        events = dict(zip(keys[1:], [[1], [1, 1], [1], [], [2]]))
        neg, pos = field.speaker_summary({k: cases[k] for k in held}, held, events)
        self.assertEqual((pos["mean"], pos["worst"]), (0.75, 0.5))
        self.assertEqual((neg["mean"], neg["worst"]), (0.5, 1.0))
        for change in (dict(speaker="tr"), dict(split="train"), dict(source_sha256=keys[0]),
                       dict(speaker=""), dict(source_sha256="x"), dict(extra=True)):
            with self.assertRaises(ValueError):
                read([rows[0], dict(rows[1], **change), *rows[2:]])
        for bad in (rows[1:], rows+rows[:1], [dict(r, split="holdout") for r in rows]):
            with self.assertRaises(ValueError):
                read(bad)

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.path = self.root / "test.wav"
        self.pcm = bytes(640 * 64 * 4) + b"\x01\x00"
        self.key = hashlib.sha256(self.pcm).hexdigest()
        self.row = dict(wav="test.wav", pcm_sha256=self.key, label=0, kind="development")
        self.make_audio(16000)

    def make_audio(self, rate):
        with wave.open(str(self.path), "wb") as f:
            f.setparams((1, 2, rate, 0, "NONE", "none"))
            f.writeframes(self.pcm)

    def test_folders_equal_manifest_and_reject_duplicates(self):
        root = self.root / "groups"
        rows = []
        for idx, (name, label) in enumerate((("k1", 1), ("k2", 2), ("negative", 0), ("ambient", 0))):
            self.path = root / name / "sample.WAV"
            self.path.parent.mkdir(parents=True)
            self.pcm = bytes([idx]) * 1282
            self.make_audio(16000)
            rows.append(json.dumps(dict(wav=str(self.path.relative_to(root)), label=label,
                                        kind="natural_negative" if name == "ambient" else "human_clip",
                                        pcm_sha256=hashlib.sha256(self.pcm).hexdigest())))
        self.assertEqual(field.folder_inputs(root), field.inputs(root, rows))
        self.path = root / "k1" / "duplicate.wav"
        self.make_audio(16000)
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            field.folder_inputs(root)

    def test_folder_rejects_unaccounted_inputs(self):
        for name in ("k1", "typo", "ambient"):
            root = self.root / ("source-" + name)
            folder = root / name
            folder.mkdir(parents=True)
            if name == "ambient":
                (folder / "link.wav").symlink_to(self.path)
            with self.assertRaises(ValueError):
                field.folder_inputs(root)

    def test_multiblock_and_partial_tail(self):
        output = io.BytesIO()
        self.assertEqual(field.stream(self.path, self.key, output), len(self.pcm) // 2)
        self.assertEqual(output.getvalue(), self.pcm)
        self.assertEqual(len(field.inputs(self.root, [json.dumps(self.row)])), 1)
        with self.assertRaises(ValueError):
            field.stream(self.path, "0" * 64)
        with self.path.open("r+b") as f:
            f.truncate(self.path.stat().st_size - 2)
        with self.assertRaises(ValueError):
            field.stream(self.path, self.key)

    def test_manifest_rejections(self):
        for patch in (dict(kind="natural_negative", label=1), dict(label=True),
                      dict(wav="../test.wav"), dict(wav=str(self.path)), dict(extra=1)):
            with self.assertRaises(ValueError):
                field.inputs(self.root, [json.dumps(dict(self.row, **patch))])
        with self.assertRaises(ValueError):
            field.inputs(self.root, [json.dumps(self.row)] * 2)
        self.make_audio(8000)
        with self.assertRaises(ValueError):
            field.inputs(self.root, [json.dumps(self.row)])

    def test_negative_exposure_and_paired_counts(self):
        cases = {"a": ("natural_negative", 0, None, 57600000),
                 "b": ("natural_negative", 0, None, 28800000),
                 "c": ("human_clip", 2, None, 16000)}
        candidate = {"a": [1, 2, 2], "b": [], "c": [2]}
        vendor = {"a": [], "b": [], "c": [1]}
        human, natural = field.summarize(cases, candidate, vendor)
        self.assertEqual(natural["hours"], 1.5)
        self.assertEqual(natural["r1"]["events_per_hour"], 2)
        self.assertEqual(natural["r1"]["negative_trigger"], 1)
        self.assertEqual(natural["qivw"]["events_per_hour"], 0)
        self.assertNotIn("hours", human)
        self.assertEqual(human["pairs"]["wrong_or_multiple/hit"], 1)
        self.assertNotIn("qivw", field.summarize(cases, candidate)[0])

    def test_early_exit_does_not_leave_a_blocked_writer(self):
        with self.assertRaises((BrokenPipeError, ValueError)):
            field.replay(Path("/bin/true"), self.path, self.key, len(self.pcm) // 2)
