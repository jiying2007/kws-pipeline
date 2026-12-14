from hashlib import sha256
import io
import json
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_matched_rooms as rooms
from tools.codex_assets import pcr02_r1_room_pack as pack


class MatchedRooms(unittest.TestCase):
    def test_same_rendering_for_grid_and_shifted_pair(self):
        lengths = []
        def replay(exe, pcm, **kwargs):
            lengths.append(len(pcm))
            return [], SimpleNamespace(stderr=b"")
        with patch.object(rooms.a, "render", return_value={"room": b"aa", "room_motor": b"bb"}), \
                patch.object(rooms.a, "run", side_effect=replay), \
                patch.object(rooms, "identity", return_value=(rooms.FOLDED, rooms.PACK)), \
                patch.object(rooms, "frames", return_value=[]), \
                patch.object(rooms, "bounds", return_value=[]):
            _, _, results = rooms.run((("base", "candidate"), 1, 2, b"cc", 7))
        for _, counts in results.values():
            self.assertEqual({k: c["trials"] for k, c in counts.items()}, {"grid": 6, "shifted": 6})
        self.assertEqual(len(lengths), 48)
        for i in range(0, len(lengths), 4):
            n = lengths[i]
            self.assertEqual(lengths[i:i+4], [n, n, n+14, n+14])

    def test_fractional_offset_pairs(self):
        previous = rooms.seeds({113: ("Vivian", 0, b"a"), 117: ("Dylan", 0, b"b")})
        seeds = rooms.phase_rooms(previous)
        self.assertEqual(len(set(seeds)), 15)
        self.assertFalse(set(seeds).intersection(previous))
        with self.assertRaises(ValueError):
            rooms.phase_rooms(seeds[:1])
        grid = [(ms, 0) for ms in range(0, 30, 5)]
        self.assertEqual(rooms.offsets(0), grid)
        for shift in range(1, 16):
            pairs = rooms.offsets(shift)
            self.assertEqual(pairs[::2], grid)
            self.assertEqual(pairs[1::2], [(ms, shift) for ms, _ in grid])
        for bad in (-1, 16):
            with self.assertRaises(ValueError):
                rooms.offsets(bad)

    def test_seed_binding(self):
        cases = {113: ("Vivian", 0, b"a"), 117: ("Dylan", 0, b"b")}
        seeds = rooms.seeds(cases)
        self.assertEqual(len(set(seeds)), 14)
        self.assertEqual(seeds[:2], [rooms.scene_seed(b"a", 3), rooms.scene_seed(b"b", 1)])
        cases[113] = ("Dylan", 0, b"a")
        with self.assertRaises(ValueError):
            rooms.seeds(cases)

    def test_only_score_surviving_events(self):
        event = [(1, 720, 1200)]
        rows = [{}, {2093: 10, 2018: 6}]
        counts = rooms.compare(event, event, rows)
        self.assertEqual((counts["targeted"], counts["weak"]), (1, 1))
        rows[1] = {2093: 10, 2330: 6}
        self.assertEqual(rooms.compare(event, event, rows)["targeted"], 0)
        self.assertEqual(rooms.compare(event, [], rows)["weak"], 0)
        for before, after in (([], event), (event, [(1, 720, 1680)]), (event*2, [])):
            with self.assertRaises(ValueError):
                rooms.compare(before, after, rows)

    def test_pack_is_blind_and_replayable(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)/"test"
            result = pack.package(dest, [(1, [bytes(1282)]), (0, [b"ab"])], 2)
            self.assertEqual((result["files"], result["samples"]), (2, 642))
            cases = pack.field.inputs(dest/"audio", (dest/"manifest.jsonl").read_text().splitlines())
            plan = list(map(json.loads, (dest/"plan.jsonl").read_text().splitlines()))
            self.assertEqual(plan, [pack.field.delivery_identity(k, cases[k][3]) for k in sorted(cases)])
            self.assertTrue(all(row[0] == "development" for row in cases.values()))
            self.assertFalse(any("label" in row or "wav" in row for row in plan))
            with self.assertRaises(FileExistsError):
                pack.package(dest, [], 0)

    def test_dual_feed_only_plan_keeps_partial_tail_and_blinds_labels(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp)/"dual"
            result = pack.package(dest, [(2, [bytes(1282)])], 1, dual=True, feed_only=True)
            cases = pack.field.inputs(dest/"audio", (dest/"manifest.jsonl").read_text().splitlines())
            key, = cases
            self.assertEqual(cases[key][1], 2)
            self.assertEqual(json.loads((dest/"plan.jsonl").read_text()), pack.field.delivery_identity(key, 641, True))
            self.assertEqual(result["cohort_sha256"], pack.field.cohort_digest(cases))
            with self.assertRaises(ValueError):
                pack.package(Path(tmp)/"room", [(2, [bytes(1282)])], 1)

    def test_tail_is_part_of_input_and_dry_run_creates_nothing(self):
        clips = [(label, i.to_bytes(2, "little"))
                 for i, label in enumerate([0]*60 + [1]*35 + [2]*35)]
        with TemporaryDirectory() as tmp, patch.object(pack, "development_clips", return_value=clips):
            dest = Path(tmp)/"dual"
            args = ["pack", "--root", tmp, "--output", str(dest), "--subset", "dual130",
                    "--feed-only", "--tail-ms", "240"]
            with patch("sys.argv", args+["--dry-run"]), patch("sys.stdout", new_callable=io.StringIO):
                pack.main()
            self.assertFalse(dest.exists())
            with patch("sys.argv", args), patch("sys.stdout", new_callable=io.StringIO):
                pack.main()
            rows = list(map(json.loads, (dest/"plan.jsonl").read_text().splitlines()))
            self.assertEqual({r["samples"] for r in rows}, {3841})
            self.assertEqual({r["pcm_sha256"] for r in rows},
                             {sha256(x+bytes(7680)).hexdigest() for _, x in clips})

    def test_failed_pack_has_no_manifest(self):
        for inputs in ([b"AB", b"AB"], [b"x"], [b"AB"]):
            with TemporaryDirectory() as tmp:
                dest = Path(tmp)/"test"
                with self.assertRaises(ValueError):
                    pack.package(dest, [(1, inputs)], 2)
                self.assertFalse((dest/"manifest.jsonl").exists())
