import ctypes
from pathlib import Path
import subprocess
import tempfile
import unittest


class DecodeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(tmp.cleanup)
        so = Path(tmp.name)/"evidence.so"
        src = Path(__file__).resolve().parents[1]/"integration/iford/evidence_decode.c"
        subprocess.run(["cc", "-std=c11", "-shared", "-fPIC", src, "-lm", "-o", so], check=True)
        cls.decode = ctypes.CDLL(str(so)).r4_decode
        cls.decode.argtypes = (ctypes.POINTER(ctypes.c_float), ctypes.c_size_t,
                               ctypes.POINTER(ctypes.c_uint8))

    def events(self, tokens, weak=()):
        buf = (ctypes.c_float*(5*len(tokens)))()
        out = (ctypes.c_uint8*len(tokens))()
        for i, token in enumerate(tokens):
            buf[5*i+token] = 1.5 if i in weak else 10
        self.assertEqual(self.decode(buf, len(tokens), out), 0)
        return [(i, word) for i, word in enumerate(out) if word]

    def test_fragmented_and_overlapping(self):
        self.assertEqual(self.events([1, 2, 0, 2, 3, 4]), [(5, 1)])
        self.assertEqual(self.events([1, 2, 3, 4, 3, 4]), [(3, 1)])
        self.assertEqual(self.events([1, 2, 3, 4, 0, 3, 4, 3, 4]), [(3, 1), (8, 2)])

    def test_short_run_needs_confirmation(self):
        self.assertEqual(self.events([3, 4, 3, 4], [1]), [])
        self.assertEqual(self.events([3, 4, 3]+[4]*8, [1]), [(10, 2)])
        self.assertEqual(self.events([3, 4, 3]+[4]*5+[0]+[4]*2, [1]), [])
