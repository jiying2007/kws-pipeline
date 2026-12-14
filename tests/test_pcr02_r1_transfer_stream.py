import unittest

from tools.codex_assets import pcr02_r1_transfer_stream as study


class TransferStreamTest(unittest.TestCase):
    def setUp(self):
        self.first = [bytes([i, 0])*480 for i in range(1, 6)]
        self.near = [bytes([i, 0])*481 for i in range(6, 9)]
        self.second = [bytes([i, 0])*480 for i in range(9, 44)]

    def test_alignment_only_inserts_before_first_word(self):
        for aligned in (False, True):
            batches = list(study.streams(self.first, self.near, self.second, aligned))
            self.assertEqual(len(batches), 7)
            for group, (targets, (pcm,)) in enumerate(batches):
                self.assertEqual(len(targets), 10)
                last = 0
                for j in range(5):
                    index = 5*group+j
                    k2, start, end = targets[2*j]
                    k1, a, last_end = targets[2*j+1]
                    self.assertEqual((k2, k1, start), (2, 1, last))
                    self.assertEqual(pcm[2*start:2*end], self.second[index])
                    self.assertEqual(pcm[2*end:2*a], self.near[index%3] + bytes(958 if aligned else 0))
                    self.assertEqual(a%480, 0 if aligned else j+1)
                    self.assertEqual(pcm[2*a:2*last_end], self.first[j])
                    last = last_end
                self.assertEqual(len(pcm), 2*last)

    def test_reject_incomplete_and_odd_pcm(self):
        for clips in (self.first[:-1], self.first[:-1]+[b"x"], self.first[:-1]+[b""]):
            with self.assertRaises(ValueError):
                list(study.streams(clips, self.near, self.second, False))
