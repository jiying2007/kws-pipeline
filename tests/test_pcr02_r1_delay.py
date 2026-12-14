import unittest
from importlib.util import find_spec
import struct

from tools.codex_assets.pcr02_r1_delay import (
    actual, consecutive, decide, evidence, phase_lead, prefix, rotate, screen, shifted, simulate,
    split_reviews, wide_gap,
)


class Delay(unittest.TestCase):
    def test_split_keeps_rejected_gains_separate_and_deduplicates_sources(self):
        probes = [(1, b"a"), (2, b"b")]
        reviews = [("g", 0, 1, b"a", "rejected"), ("g", 1, 2, b"b", "accepted")]
        targets = [(1, 0, 10), (2, 10, 20), (1, 20, 30), (2, 30, 40)]
        report = split_reviews(probes, reviews, targets, [(2, 11, 18)], [(1, 1, 8), (1, 21, 28)])
        self.assertEqual(report["rejected"]["gained_sources"], [0])
        self.assertEqual(report["rejected"]["after"], 2)
        self.assertEqual(report["accepted"]["lost_sources"], [1])
        for rows, labels in [(reviews[::-1], targets), (reviews, targets[:-1]),
                             (reviews, targets[::-1]), (reviews[:1], targets)]:
            with self.assertRaises(ValueError):
                split_reviews(probes, rows, labels, [], [])

    def test_lead_preserves_interference_and_translates_labels_once(self):
        original = bytearray(range(20))
        labels = [(1, 0, 3), (2, 5, 10)]
        data, targets = phase_lead(original, labels, 10)
        self.assertEqual(data, bytes(320) + bytes(range(20)))
        self.assertEqual(targets, [(1, 160, 163), (2, 165, 170)])
        self.assertEqual(phase_lead(original, labels, 0), (bytes(range(20)), labels))

    def setUp(self):
        self.pos = [720 + i * 480 for i in (0, 6, 13, 19, 28, 33)]
        self.ids = [1027, 1401, 1462, 2093, 1462, 2093]
        self.event = (1, self.pos[0], self.pos[3])

    def choose(self, selective=True):
        return decide(self.pos[0], self.pos[3], self.pos, self.ids, selective)

    def test_deadlines_and_early_mismatch(self):
        end = self.pos[3]
        self.assertEqual(self.choose(), (2, end+14*480, self.pos[2]))
        self.pos[5] += 480
        self.assertEqual(self.choose(), (1, end+14*480, self.pos[0]))
        self.pos[4] += 480
        self.assertEqual(self.choose(), (1, end+9*480, self.pos[0]))
        self.pos[4] = end+480
        self.ids[4] = 1401
        self.assertEqual(self.choose(), (1, end+480, self.pos[0]))

    def test_actual_callbacks_are_scored_by_onset_and_submission(self):
        targets = [(1, 0, 2000), (2, 2200, 6000)]
        a = (1, 720, 1680)
        b = (1, 2640, 4080)
        c = (2, 3600, 5520)
        report = actual(targets, ([a, b], [1920, 4480]), ([a, c], [2560, 5760]))
        self.assertEqual(report["k1_delta_samples"], {640: 1})
        self.assertEqual(report["extras"], [1, 0])
        self.assertEqual(report["gained"], [1])
        self.assertEqual(report["removed"], [b])
        self.assertEqual(report["added"], [c])
        with self.assertRaises(ValueError):
            actual(targets, ([a], []), ([], []))
        with self.assertRaises(ValueError):
            actual(targets, ([], []), ([c, c], [5760, 5760]))

    def test_current_peak_features_do_not_read_a_suffix(self):
        points = [720 + i*480 for i in (0, 9, 16, 22)]
        rows = [{} for _ in range(23)]
        for i, token in zip((0, 9, 16, 22), self.ids):
            rows[i] = {token: 9, 0: 1, 1900: 3 if i == 0 else 7}
        self.assertEqual(prefix(points[0], points[-1], points, self.ids[:4]), points)
        features = evidence(points, rows)
        self.assertEqual(features, [9, 7, 6, 6, 2, 2, 2])
        self.assertTrue(screen(features))
        for i, value in enumerate((8, 6, 7, 5.99, 1.99, 1.99, 1.99)):
            self.assertFalse(screen(features[:i] + [value] + features[i+1:]))
        with self.assertRaises(ValueError):
            evidence(points[:3]+[points[3]-1], rows)
        peaks = list(zip(points + [720+30*480, 720+34*480], self.ids))
        def run(word):
            return simulate([(1, points[0], points[-1])], [11520], peaks, [(word, 0, 18000)],
                            19200, True, rows)
        self.assertEqual(run(2)["gained"], [0])
        self.assertEqual(run(1)["lost"], [0])
        rows[0][1900] = 3.01
        self.assertEqual(run(1)["k1_delay_samples"], {0: 1})
        self.assertEqual(run(2)["changed"], 0)

    def test_gate_uses_only_prefix(self):
        self.pos[1] += 480
        self.assertEqual(self.choose()[1], self.pos[3])
        self.assertEqual(self.choose(False)[0], 2)
        self.pos[1] -= 960
        self.pos[2] -= 480
        self.assertEqual(self.choose()[1], self.pos[3])
        self.ids[2] = 1932
        self.assertEqual(self.choose(False)[1], self.pos[3])

    def test_label_does_not_change_decision(self):
        for word in (1, 2):
            report = simulate([self.event], [10240], list(zip(self.pos, self.ids)),
                              [(word, 0, 20000)], 20000, True)
            self.assertEqual(report["changed"], 1)
            self.assertEqual(report["gained"], [0] if word == 2 else [])
            self.assertEqual(report["lost"], [0] if word == 1 else [])
            self.assertEqual(report["k1_delay_samples"], {6400: 1} if word == 1 else {})

    def test_eof_and_missing_delivery(self):
        report = simulate([self.event], [10240], list(zip(self.pos[:4], self.ids)),
                          [(1, 0, 11000)], 11000, True)
        self.assertEqual(report["unfinished"], 1)
        self.assertEqual(report["k1_delay_samples"], {760: 1})
        with self.assertRaises(ValueError):
            simulate([self.event], [], [], [], 11000, True)

    def test_disjoint_interference(self):
        self.assertEqual(rotate({"s": list(range(12))}, 2, 1)["s"][4], 5)
        with self.assertRaises(ValueError):
            rotate({"s": list(range(6))}, 2, 1)
        with self.assertRaises(ValueError):
            rotate({"s": list(range(12))}, 2, 5)
        self.assertEqual(rotate({"s": list(range(18))}, 2, 5)["s"][6], 11)

    def test_timing_only_requires_both_gates(self):
        def at(a, b, c):
            return [720+480*i for i in (0, a, a+b, a+b+c)]
        self.assertTrue(wide_gap(at(11, 7, 6)))
        self.assertTrue(wide_gap(at(5, 11, 6)))
        self.assertFalse(wide_gap(at(10, 10, 6)))
        self.assertFalse(wide_gap(at(11, 6, 6)))
        self.assertFalse(wide_gap(at(11, 7, 7)))
        points = at(11, 7, 6)
        events = [(1, points[0], points[-1])]
        peaks = list(zip(points + [points[-1]+3840, points[-1]+6240], self.ids))
        report = simulate(events, [12800], peaks, [(2, 0, 19200)], 19200, True, timing_only=True)
        self.assertEqual(report["gained"], [0])

    @unittest.skipUnless(find_spec("numpy"), "research dependency")
    def test_shift_preserves_target_and_does_not_clip(self):
        probes = [(2, struct.pack("<h", 6))]
        for ms in (-600, -300, 0, 300, 600):
            data, targets = shifted({"s": ["x"]}, {"x": struct.pack("<h", 4)}, probes, ms)
            self.assertEqual(targets, [(2, 9600, 9601)])
            self.assertEqual(len(data)//2, 19201+8000)
            self.assertEqual(struct.unpack_from("<h", data, 19200)[0], 3 if ms else 5)
            self.assertEqual(struct.unpack_from("<h", data, 19200+32*ms)[0], 2 if ms else 5)

    def test_adjacent_targets_and_intervening_callback(self):
        data, labels = consecutive([(2, b"ab"), (1, b"1234"), (2, b"cd")])
        self.assertEqual(data, b"1234ab" + bytes(16000) + b"1234cd" + bytes(16000))
        self.assertEqual(labels, [(1, 0, 2), (2, 2, 3), (1, 8003, 8005), (2, 8005, 8006)])
        report = simulate([self.event, (2, 11000, 16560)], [10240, 16640],
                          list(zip(self.pos, self.ids)), [(1, 0, 10000), (2, 10000, 18000)],
                          20000, True)
        self.assertEqual(report["conflicts"], 1)
        self.assertEqual(report["lost"], [0])
