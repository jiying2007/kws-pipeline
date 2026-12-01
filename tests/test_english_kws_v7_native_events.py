"""Exercise native V7 events using three synthetic tones and untrained, analytic weights."""
from array import array
import ctypes as ct
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
import verify_v7_pytorch_c11_parity as parity


class Event(ct.Structure):
    _fields_ = [("detected", ct.c_uint32), ("keyword_id", ct.c_uint32),
                ("available_after_sample", ct.c_uint64)]


FrameCallback = ct.CFUNCTYPE(None, ct.c_void_p, ct.POINTER(ct.c_float), ct.c_uint64,
                            ct.c_uint64, ct.POINTER(Event))


def analytic_pack(blank_bias=1.0):
    # Three FFT bins drive three hidden channels through the residual path.
    # Unused Mel channels each need one nonempty bin for the native pack loader.
    values = [0.0] * 54236
    output_offset = 43876 - 4 - 4 * 96
    for hidden, frequency_bin in enumerate((16, 32, 64)):
        values[hidden * 40 + hidden] = 1
        values[43876 + frequency_bin * 40 + hidden] = 1
        values[output_offset + (hidden + 1) * 96 + hidden] = 1
    values[43876 + 3:43876 + 40] = [1] * 37
    values[43876 - 4] = blank_bias
    values[-40:] = [1] * 40
    return struct.pack("<8sII", b"KWSV7C01", 1, len(values)) + struct.pack("<54236f", *values)


def tone_pcm():
    buf = []
    for frequency_bin in (16, 32, 64, 0) * 2:
        for index in range(1024):
            buf.append(round(12000 * math.sin(2 * math.pi * frequency_bin * index / 512)))
    return array("h", buf)


class NativeEvents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.root = Path(cls.tmp.name)
        compiler = shutil.which(os.environ.get("CC", "cc"))
        if compiler is None:
            raise unittest.SkipTest("C compiler unavailable")
        source = ROOT / "research" / "english_kws_v7"
        args = [compiler, "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
                "-ffp-contract=off", "-fno-fast-math", source / "v7_ctc.c", source / "v7_kws_stream.c"]
        cls.runner = cls.root / "dump"
        subprocess.run([*args, source / "v7_c11_dump_logits.c", "-lm", "-o", cls.runner], check=True)
        lib_path = cls.root / "libv7.so"
        subprocess.run([*args, "-shared", "-fPIC", "-lm", "-o", lib_path], check=True)
        cls.native = ct.CDLL(str(lib_path))
        n = cls.native
        n.en_v7_kws_model_bytes.restype = ct.c_size_t
        n.en_v7_kws_stream_bytes.restype = ct.c_size_t
        n.en_v7_kws_model_load.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_uint32]
        n.en_v7_kws_stream_init.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_uint64, ct.c_uint64]
        n.en_v7_kws_stream_reset.argtypes = [ct.c_void_p]
        n.en_v7_kws_discontinuity.argtypes = [ct.c_void_p, ct.c_uint64]
        n.en_v7_kws_feed.argtypes = [ct.c_void_p, ct.c_void_p, ct.c_size_t, ct.c_uint64,
                                     FrameCallback, ct.c_void_p]

    def test_native_file_export_and_legacy_logits(self):
        pack = self.root / "fixture.pack"
        pcm = self.root / "tones.pcm"
        logits = self.root / "logits"
        events = self.root / "events"
        pack.write_bytes(analytic_pack())
        samples = tone_pcm()
        pcm.write_bytes(struct.pack(f"<{len(samples)}h", *samples))
        for keyword in (1, 2):
            with self.subTest(keyword=keyword):
                args = [self.runner, pack, pcm, str(keyword), logits]
                subprocess.run(args, check=True)
                old_logits = logits.read_bytes()
                subprocess.run([*args, events], check=True)
                self.assertEqual(logits.read_bytes(), old_logits)
                self.assertEqual(parity.read_native_events(events),
                                 [(keyword, 12, 2432), (keyword, 37, 6432)])

    def test_stream_chunking_cooldown_reset_and_gap(self):
        pack = analytic_pack()
        pcm = tone_pcm()
        n = self.native
        model = ct.create_string_buffer(n.en_v7_kws_model_bytes())
        stream = ct.create_string_buffer(n.en_v7_kws_stream_bytes())
        self.assertEqual(n.en_v7_kws_model_load(model, pack, len(pack), 2), 0)
        found = []

        @FrameCallback
        def record(_user, _logits, frame, sample, event):
            if event.contents.detected:
                found.append((event.contents.keyword_id, frame, sample, event.contents.available_after_sample))

        def feed(start, end, clock_offset=0):
            pos = start
            for step in (17, 1, 511, 160, 999, 33, 1679, 472, 2401, 4096):
                size = min(step, end - pos)
                if size:
                    self.assertEqual(n.en_v7_kws_feed(stream, pcm.buffer_info()[0] + 2 * pos, size,
                                                      pos + clock_offset, record, None), 0)
                    pos += size
            self.assertEqual(pos, end)

        for max_gap, cooldown, expected in [
            (16000, 0, [(2, 12, 2432, 2432), (2, 37, 6432, 6432)]),
            (16000, 5000, [(2, 12, 2432, 2432)]),
            (159, 0, []),
        ]:
            with self.subTest(gap=max_gap, cooldown=cooldown):
                found.clear()
                self.assertEqual(n.en_v7_kws_stream_init(stream, model, max_gap, cooldown), 0)
                feed(0, 2432)
                self.assertEqual(found, expected[:1])
                feed(2432, len(pcm))
                self.assertEqual(found, expected)

        found.clear()
        self.assertEqual(n.en_v7_kws_stream_init(stream, model, 16000, 0), 0)
        feed(0, 2048)
        self.assertEqual(n.en_v7_kws_discontinuity(stream, 2208), 0)
        feed(2048, 4096, clock_offset=160)
        self.assertEqual(found, [])
        self.assertEqual(n.en_v7_kws_stream_reset(stream), 0)
        feed(0, 2432)
        self.assertEqual(found, [(2, 12, 2432, 2432)])

    def test_reject_swapped_pack_candidate_or_snapshot(self):
        pack = analytic_pack()
        plan = {"candidate_id": "hey-mero-v7"}
        source = "a" * 64
        manifest = {"schema": "english-kws-dual-track-v7-model-manifest-v1",
                    "candidate": "MERO", "candidate_id": plan["candidate_id"],
                    "candidate_manifest_sha256": source,
                    "pack_bytes": len(pack), "pack_sha256": parity.sha(pack)}
        parity.verify_pack_binding(pack, manifest, "MERO", plan, source)
        for payload, candidate, snapshot in [(analytic_pack(2), "MERO", source),
                                              (pack, "VOSEN", source), (pack, "MERO", "b" * 64)]:
            with self.assertRaisesRegex(ValueError, "CANDIDATE_MODEL_MANIFEST_BINDING"):
                parity.verify_pack_binding(payload, manifest, candidate, plan, snapshot)


if __name__ == "__main__":
    unittest.main()
