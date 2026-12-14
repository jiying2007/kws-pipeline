import ctypes
import hashlib
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from tools.codex_assets.npu_r8_joint import extend, joins
from tools.codex_assets.npu_r8_consensus import combine


class JointTest(unittest.TestCase):
    def setUp(self):
        self.rows = [({"file_sha256": str(i)}, None, bytes([i])*1000, int(i >= 16),
                      [1, 2, 1, 2] if i < 9 else [4, 3, 4]) for i in range(30)]

    def test_join_isolation(self):
        rows = self.rows.copy()
        sha = lambda buf: hashlib.sha256(buf).hexdigest()
        evidence = extend(rows, {"train": self.rows}, sha)
        self.assertEqual(len(rows), 46)
        self.assertEqual({key for a, b, _ in evidence for key in (a, b)}, set(map(str, range(16))))
        self.assertEqual(len({d for _, _, d in evidence}), 16)
        with self.assertRaises(ValueError):
            extend(self.rows.copy(), {"train": self.rows, "held": rows[30:]}, sha)

    def test_fail_closed(self):
        with self.assertRaises(ValueError):
            list(joins(self.rows[:-1]))
        self.rows[0] = (self.rows[0][0], None, bytes(165000), 0, [1, 2, 1, 2])
        with self.assertRaises(ValueError):
            list(joins(self.rows))

    def test_voting(self):
        self.assertEqual(combine([], [[0, 1]], [[5, 1]]), [[5, 1]])
        self.assertEqual(combine([], [[0, 1]], [[6, 1]]), [])
        self.assertEqual(combine([], [[0, 1]], [[1, 2]]), [])
        self.assertEqual(combine([[5, 2]], [[0, 1]], [[5, 1]]), [[5, 2]])
        self.assertEqual(combine([[0, 1], [50, 1]], [[1, 1]], [[2, 1]]), [[0, 1], [50, 1]])
        with self.assertRaises(ValueError):
            combine([], [[1, 3]], [])

    @unittest.skipUnless(sys.platform.startswith("linux") and shutil.which("cc"), "Linux C11")
    def test_c_reference(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib = Path(tmp)/"vote.so"
            subprocess.run(["cc", "-std=c11", "-Werror", "-shared", "-fPIC", "-x", "c",
                            "-Iintegration/iford", "-", "-o", lib], cwd=ROOT, check=True,
                           input=b'#include "observer_vote.h"\n'
                                 b'unsigned accept_hit(observer_vote *s, uint64_t t, unsigned p, unsigned k)'
                                 b'{ return vote_accept(s,t,p,k); }')
            fn = ctypes.CDLL(str(lib)).accept_hit
            fn.argtypes = [ctypes.c_void_p, ctypes.c_uint64, ctypes.c_uint, ctypes.c_uint]
            rng = random.Random(1212)
            for _ in range(50):
                state = (ctypes.c_uint64 * 9)()
                events = [[], [], []]
                actual = []
                for frame in range(150):
                    for path in range(3):
                        word = rng.choice([0, 0, 0, 0, 1, 2])
                        if word:
                            events[path].append([frame, word])
                        if fn(state, frame, path, word):
                            actual.append([frame, word])
                self.assertEqual(actual, combine(*events))
