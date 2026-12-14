import subprocess
import unittest

from tools.codex_assets.pcr02_arm_replay import check_gain, compare, split_cases


class ArmReplay(unittest.TestCase):
    def test_split_cases(self):
        clips = [(2, b"ab")] * 63
        cases = list(split_cases(clips))
        self.assertEqual(len(set((i, ms) for i, ms, _ in cases)), 13)
        self.assertEqual(cases[0], (56, 10, bytes(320)+b"ab"+bytes(8960)))
        clips[35] = (1, b"ab")
        with self.assertRaises(ValueError):
            list(split_cases(clips))

    def test_gain(self):
        before = self.result()
        before.stdout = b""
        before.stderr = before.stderr.split(b"\n", 1)[1].replace(b"events=1", b"events=0")
        hit = self.result()
        hit.stdout = hit.stdout.replace(b'id":1', b'id":2').replace(b'slot":1', b'slot":0')
        hit.stderr = hit.stderr.replace(b"DELIVERY 1 ", b"DELIVERY 2 ")
        self.assertEqual(check_gain(before, hit, hit, bytes(2560))["k2"], 1)
        for old, result in ((hit, hit), (before, self.result())):
            with self.assertRaises(ValueError):
                check_gain(old, result, result, bytes(2560))

    def result(self, end=620, delivery=640, pack="b"):
        row = '{"keyword_id":1,"slot":1,"end_sample":%d}\n' % end
        stats = (f"R1_DELIVERY 1 {delivery}\nR1_DELIVERY_COMPLETE 1280\n"
                 f"bytes=2560 events=1 model={'a'*64} pack={pack*64}\n")
        return subprocess.CompletedProcess([], 0, row.encode(), stats.encode())

    def test_matching(self):
        self.assertEqual(compare(self.result(), self.result(), bytes(2560))["k1"], 1)

    def test_mismatch(self):
        for arg in (dict(end=621), dict(delivery=1280), dict(pack="c"), dict(pack="z")):
            with self.subTest(arg=arg), self.assertRaises(ValueError):
                compare(self.result(), self.result(**arg), bytes(2560))
