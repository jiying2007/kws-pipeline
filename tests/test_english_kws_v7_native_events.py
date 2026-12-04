"""Exercise native V7 events and frame logits using public synthetic fixtures."""
from array import array
import ctypes as ct
import json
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
sys.path.insert(0, str(ROOT / "research" / "english_kws_v7"))
import v7_device_binding as binding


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


def signed_projection_pack(projected_bias, taps):
    # Zero PCM -> normalized Mel[0]=-2 -> input Linear channel[0]=-1.
    # The training graph has no ReLU between this affine projection and
    # the first memory block. The block's linear projection fills the
    # five-tap kernel, while memory.bias=2 keeps the residual positive.
    values = [0.0] * 54236
    values[0] = 0.5
    first_block = 40 * 96 + 96
    values[first_block] = 1.0
    values[first_block + 96 * 96] = projected_bias
    first_memory = first_block + 96 * 96 + 96
    values[first_memory:first_memory + 5] = taps
    values[first_memory + 96 * 5] = 2.0
    output = 43876 - 4 - 4 * 96
    values[output + 96] = 1.0
    values[output + 2 * 96] = -1.0
    values[43876 - 4] = 0.5
    values[43876 - 1] = -0.5
    values[43876:43876 + 40] = [1.0] * 40
    values[43876 + 257 * 40] = 2.0
    values[-40:] = [1.0] * 40
    return struct.pack("<8sII", b"KWSV7C01", 1, len(values)) + struct.pack("<54236f", *values)


def tone_pcm():
    buf = []
    for frequency_bin in (16, 32, 64, 0) * 2:
        for index in range(1024):
            buf.append(round(12000 * math.sin(2 * math.pi * frequency_bin * index / 512)))
    return array("h", buf)


def nonzero_pcm(generator, samples):
    """Recreate the registered PCM16 bytes with the standard library only."""
    if generator == "legacy-events":
        return tone_pcm()
    values = []
    if generator == "mixed":
        for n in range(6400):
            first = 800. + 9000. * math.sin(2. * math.pi * 997. * n / 16000.)
            other = (3000. * math.cos(2. * math.pi * 213.5 * n / 16000.)
                     + 1500. * math.sin(2. * math.pi * 3901. * n / 16000.))
            values.append(max(-32768, min(32767, round(first + other))))
        for index, value in {0: -32768, 55: 32767, 56: -32768, 455: 32767,
                             456: -32768, 511: 32767, 512: -32768, 6399: 32767}.items():
            values[index] = value
    elif generator == "chirp":
        state = 20261205
        for n in range(8192):
            state = (1664525 * state + 1013904223) & 0xffffffff
            noise = ((state >> 16) - 32768) / 32768.
            phase = 2. * math.pi * (80. * n / 16000. + 7520. * n * n / (2. * 16000. * 8191.))
            value = (-450. + 12000. * math.sin(phase) + 1500. * noise
                     + 1200. * (-1. if n % 2 else 1.))
            values.append(max(-32768, min(32767, round(value))))
    else:
        raise ValueError("unknown registered PCM generator")
    return array("h", values[:samples])


def collapsed_tokens(logits):
    result, previous = [], None
    for frame in logits:
        token = max(range(4), key=frame.__getitem__)
        if token != previous and token != 0:
            result.append(token)
        previous = token
    return result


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
                "-ffp-contract=off", "-fno-fast-math", source / "v7_ctc.c", source / "v7_kws_stream.c",
                source / "v7_device_binding.c", ROOT / "tools" / "sha256.c"]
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

    def test_nonzero_frontend_and_dense_memory_match_saved_pytorch(self):
        # The reference is the preserved first PyTorch return, not a C-derived
        # oracle. CI reads invented weights and uses no NumPy/Torch or audio corpus.
        source = ROOT / "research/english_kws_v7/tests/nonzero_parity_v1"
        raw = (source / "fixture.json").read_bytes()
        self.assertEqual(parity.sha(raw), "69ac5f3ee369c3b316a6876cfbe29fb40cdb48ebf4698e6dc914c47945e57156")
        fixture = json.loads(raw)
        self.assertEqual(fixture["tolerance"], {"atol": 0.002, "rtol": 0.002})
        pack = (source / "dense.kwv7").read_bytes()
        self.assertEqual(len(pack), fixture["dense_pack"]["bytes"])
        self.assertEqual(parity.sha(pack), fixture["dense_pack"]["sha256"])
        legacy = analytic_pack()
        self.assertEqual(parity.sha(legacy), fixture["legacy_pack_sha256"])
        n = self.native
        model = ct.create_string_buffer(n.en_v7_kws_model_bytes())
        stream = ct.create_string_buffer(n.en_v7_kws_stream_bytes())
        observed = []

        @FrameCallback
        def record(_user, logits, frame, sample, event):
            e = event.contents
            observed.append((frame, sample, tuple(logits[:4]), e.detected,
                             e.keyword_id, e.available_after_sample))

        prefixes = {}
        for row in fixture["rows"]:
            pcm = nonzero_pcm(row["generator"], row["samples"])
            encoded = struct.pack(f"<{len(pcm)}h", *pcm)
            self.assertEqual(len(encoded), row["pcm_bytes"])
            self.assertEqual(parity.sha(encoded), row["pcm_sha256"])
            expected = fixture["golden_logits"][row["golden"]][:row["frames"]]
            self.assertEqual(row["frames"], 1 + (len(pcm) - 512) // 160)
            self.assertEqual(parity.sha(struct.pack(f"<{4 * len(expected)}f",
                                                   *(v for frame in expected for v in frame))),
                             row["logits_f32le_sha256"])
            self.assertEqual(collapsed_tokens(expected), row["tokens"])
            for keyword in fixture["candidate_ids"]:
                selected = pack if row["pack"] == "dense.kwv7" else legacy
                self.assertEqual(n.en_v7_kws_model_load(model, selected, len(selected), keyword), 0)
                whole = None
                for chunks in [(len(pcm),), fixture["fragmented_feed"]]:
                    with self.subTest(row=row["id"], keyword=keyword, chunks=chunks):
                        self.assertEqual(n.en_v7_kws_stream_init(
                            stream, model, fixture["decoder"]["max_gap_samples"],
                            fixture["decoder"]["cooldown_samples"]), 0)
                        observed.clear()
                        offset, index = 0, 0
                        while offset < len(pcm):
                            count = min(chunks[index % len(chunks)], len(pcm) - offset)
                            self.assertEqual(n.en_v7_kws_feed(stream, pcm.buffer_info()[0] + 2 * offset,
                                                             count, offset, record, None), 0)
                            offset += count
                            index += 1
                        self.assertEqual(len(observed), row["frames"])
                        for frame, (actual, reference) in enumerate(zip(observed, expected)):
                            event = frame in row["event_frames"]
                            self.assertEqual((actual[0], actual[1], *actual[3:]),
                                             (frame, 512 + 160 * frame, int(event),
                                              keyword if event else 0, 512 + 160 * frame))
                            for value, target in zip(actual[2], reference):
                                self.assertTrue(math.isfinite(value))
                                # Same asymmetric allclose condition as the parity CLI.
                                self.assertLessEqual(abs(value - target), 0.002 + 0.002 * abs(target))
                        self.assertEqual(collapsed_tokens([r[2] for r in observed]), row["tokens"])
                        encoded_logits = struct.pack(f"<{4 * len(observed)}f",
                                                     *(v for r in observed for v in r[2]))
                        trace = (encoded_logits, [(r[0], r[1], *r[3:]) for r in observed])
                        if whole is None:
                            whole = trace
                        else:
                            self.assertEqual(trace, whole)
                self.assertIsNotNone(whole, "no successful saved-reference trace")
                if keyword == 1 and row["generator"] == "chirp":
                    prefixes[row["samples"]] = whole
        # The final sample completes one frame, without changing any earlier frame.
        self.assertEqual(prefixes[8191][0], prefixes[8192][0][:-16])
        self.assertEqual(prefixes[8191][1], prefixes[8192][1][:-1])

    def test_signed_input_projection_and_causal_memory_match_training_graph(self):
        # Exact binary fractions give an analytic oracle independent of the
        # C implementation, with no trained weights, torch or corpus access.
        # ReLU belongs after each residual memory block, not after input.
        cases = [
            (0.0, [0.5, 0.25, 0.125, 0.0625, 0.03125],
             [31 / 32, 29 / 32, 25 / 32, 17 / 32] + [1 / 32] * 33),
            # A biased projection is padded with zeros, not the bias.
            (3.0, [1, 2, 4, 8, 16], [33, 49, 57, 61] + [63] * 33),
        ]
        pcm = array("h", [0] * 6400)
        n = self.native
        model = ct.create_string_buffer(n.en_v7_kws_model_bytes())
        stream = ct.create_string_buffer(n.en_v7_kws_stream_bytes())
        observed = []

        @FrameCallback
        def record(_user, logits, frame, sample, event):
            observed.append((frame, sample, tuple(logits[:4]), event.contents.detected))

        for projected_bias, taps, expected_hidden in cases:
            pack = signed_projection_pack(projected_bias, taps)
            expected = [(0.5, value, -value, -0.5) for value in expected_hidden]
            for keyword in (1, 2):
                self.assertEqual(n.en_v7_kws_model_load(model, pack, len(pack), keyword), 0)
                for chunks in [(6400,), (1, 511, 159, 1, 160, 352, 17, 999)]:
                    with self.subTest(bias=projected_bias, keyword=keyword, chunks=chunks):
                        self.assertEqual(n.en_v7_kws_stream_init(stream, model, 16000, 0), 0)
                        observed.clear()
                        offset = 0
                        index = 0
                        while offset < len(pcm):
                            count = min(chunks[index % len(chunks)], len(pcm) - offset)
                            self.assertEqual(n.en_v7_kws_feed(
                                stream, pcm.buffer_info()[0] + 2 * offset, count, offset, record, None), 0)
                            offset += count
                            index += 1
                        self.assertEqual(observed, [
                            (frame, 512 + 160 * frame, logits, 0)
                            for frame, logits in enumerate(expected)
                        ])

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

    def test_frozen_device_entry_swaps_runtime_identities_and_working_point(self):
        frontend, firmware = parity.sha(b"fixture AFE"), parity.sha(b"fixture firmware")
        pcm = self.root / "binding.pcm"
        samples = tone_pcm()
        pcm.write_bytes(struct.pack(f"<{len(samples)}h", *samples))
        records = {}
        for candidate, bias, cooldown in [("VOSEN", 1.0, 0), ("MERO", 2.0, 5000)]:
            pack = analytic_pack(bias)
            candidate_id, keyword = binding.CANDIDATES[candidate]
            manifest = {"schema": "english-kws-dual-track-v7-model-manifest-v1",
                        "candidate": candidate, "candidate_id": candidate_id,
                        "pack_sha256": parity.sha(pack), "pack_bytes": len(pack)}
            point = {"schema": "english-kws-v7-frozen-working-point-v1",
                     "candidate_id": candidate_id, "pack_sha256": parity.sha(pack),
                     "max_gap_samples": 16000, "cooldown_samples": cooldown}
            record = binding.encode(pack, manifest, point, frontend, firmware)
            pack_path = self.root / (candidate + ".pack")
            record_path = self.root / (candidate + ".binding")
            pack_path.write_bytes(pack)
            record_path.write_bytes(record)
            records[candidate] = (pack_path, record_path, parity.sha(record), str(keyword))
            with self.assertRaises(ValueError):
                binding.encode(pack, manifest, dict(point, candidate_id="different"),
                               frontend, firmware)

        def run(pack, record, pin, keyword, active_frontend=frontend, active_firmware=firmware):
            events = self.root / "bound-events"
            events.unlink(missing_ok=True)
            proc = subprocess.run([self.runner, "--frozen", record, pin, active_frontend,
                                   active_firmware, pack, pcm, keyword, self.root / "bound-logits",
                                   events], capture_output=True)
            return proc.returncode, parity.read_native_events(events) if events.exists() else []

        for own, other in [("VOSEN", "MERO"), ("MERO", "VOSEN")]:
            pack, record, pin, keyword = records[own]
            foreign_pack, foreign_record, foreign_pin, foreign_keyword = records[other]
            expected = [(int(keyword), 12, 2432)]
            if own == "VOSEN":
                expected.append((int(keyword), 37, 6432))
            self.assertEqual(run(pack, record, pin, keyword), (0, expected))
            for args in [(foreign_pack, record, pin, keyword), (pack, foreign_record, pin, keyword),
                         (foreign_pack, foreign_record, foreign_pin, keyword),
                         (pack, record, pin, foreign_keyword), (pack, record, pin, keyword, firmware),
                         (pack, record, pin, keyword, frontend, frontend)]:
                status, events = run(*args)
                self.assertNotEqual(status, 0)
                self.assertEqual(events, [])

        record = records["VOSEN"][1]
        original = record.read_bytes()
        record.write_bytes(original[:20] + (10000).to_bytes(8, "little") + original[28:])
        self.assertNotEqual(run(*records["VOSEN"])[0], 0)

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
