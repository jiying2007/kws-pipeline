import struct
import unittest

from tools.codex_assets import pcr02_r1_band_windows as band


class BandWindows(unittest.TestCase):
    def test_isolation_keeps_length_and_sample_position(self):
        self.assertEqual(band.isolate(b"00112233", 1, 3), b"\0\x001122\0\0")
        for bounds in ((-1, 2), (1, 1), (1, 5)):
            with self.assertRaises(ValueError):
                band.isolate(b"00112233", *bounds)

    def test_same_total_does_not_hide_changed_keyword(self):
        report = {"clean": dict(missed=[0])}
        for key in band.EXPECTED:
            report[key] = dict(missed=[0, 1])
            for suffix in ("context", "target", *(f"fold{d}" for d in band.DIVISORS)):
                report[key+"_"+suffix] = dict(missed=[0, 2])
        changes = band.contrasts(report, [1, 1, 2])
        self.assertEqual(changes["common_new_misses"], [1])
        self.assertEqual(changes["linear"]["fold32"]["K1"], dict(gained=[1], lost=[]))
        self.assertEqual(changes["alaw"]["fold32"]["K2"], dict(gained=[], lost=[2]))

    def test_swap_is_sample_exact_and_reversible(self):
        a, b = b"00112233", b"aabbccdd"
        target, context = band.swap(a, b, 1, 3)
        self.assertEqual((target, context), (b"00bbcc33", b"aa1122dd"))
        self.assertEqual(band.swap(target, context, 1, 3), (a, b))
        for args in ((a, b, -1, 2), (a, b, 3, 3), (a, b, 1, 5), (a, b[:-2], 1, 3)):
            with self.assertRaises(ValueError):
                band.swap(*args)

    def test_fold_sign_saturation_and_arbitrary_boundaries(self):
        samples = [100, 200, -32768, 32767, 32767, -32768, -32768, 0, 100, 99]
        pcm = struct.pack("<10h", *samples)
        for div in band.DIVISORS:
            expected = []
            for i, x in enumerate(samples):
                delta = x - (samples[i-1] if i else 0)
                y = x + ((-delta if i % 2 else delta)//div)
                expected.append(min(32767, max(-32768, y)))
            output = band.fold(pcm, div)
            self.assertEqual(struct.unpack("<10h", output), tuple(expected))
            for i in range(1, len(samples)):
                chunks = band.fold(pcm[:2*i], div) + band.fold(pcm[2*i:], div, samples[i-1], i)
                self.assertEqual(output, chunks)
        for data, div in ((b"", 8), (b"a", 8), (pcm, 0)):
            with self.assertRaises(ValueError):
                band.fold(data, div)

    def test_phase_and_surrounding_context(self):
        data = {k: b"ab"*160000 for k in ("clean", "linear", "alaw")}
        source = (1, 100777, 112345)
        rows = list(band.windows(data, source))
        self.assertEqual(len(rows), 15)
        for key, audio, (word, start, end) in rows:
            self.assertEqual(word, 1)
            self.assertEqual((source[1]-start)%1920, 0)
            self.assertEqual(end-start, source[2]-source[1])
            self.assertEqual(len(audio)//2-end, 32000)
        with self.assertRaises(ValueError):
            list(band.windows(data, (1, 3000, 9000)))

    def test_stream_keeps_previous_sample_across_chunks(self):
        data = struct.pack("<3h", 30000, -31000, 5000)*180000
        for divisor in band.DIVISORS:
            self.assertEqual(band.fold_stream(data, divisor), band.fold(data, divisor))
