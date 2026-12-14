import base64
from hashlib import sha256
import io
import json
import re
import unittest
from unittest.mock import patch
import wave

from tools.codex_assets import pcr02_r1_listen as listen


class Listening(unittest.TestCase):
    def test_clip_identity_and_pcm(self):
        pcm = bytes(range(100))
        key = sha256(pcm).hexdigest()
        with patch.object(listen, "CASES", [("group", 4, 1, "accepted", key)]):
            row = ("group", 4, 1, pcm, "accepted")
            clips = listen.collect([row])
            for bad in ([], [row, row], [(*row[:3], bytes(100), row[4])],
                        [(*row[:2], 2, *row[3:])], [(*row[:4], "rejected")]):
                with self.assertRaises(ValueError):
                    listen.collect(bad)
        page = listen.render(clips)
        self.assertNotIn("accepted", page)
        self.assertNotIn("group", page)
        data = json.loads(re.search(r"const clips=(.+), choices=", page)[1])
        self.assertEqual(data[0][0], key)
        with wave.open(io.BytesIO(base64.b64decode(data[0][1]))) as audio:
            self.assertEqual(audio.getparams()[:3], (1, 2, 16000))
            self.assertEqual(audio.readframes(audio.getnframes()), pcm)

    def test_answers_require_full_set_and_preserve_uncertainty(self):
        answers = {row[-1]: listen.CHOICES[-1] for row in listen.CASES}
        ballot = dict(version=listen.VERSION, answers=answers)
        result = listen.summarize(ballot)
        self.assertEqual(len(result), 12)
        self.assertTrue(all(r["heard"] == listen.CHOICES[-1] for r in result))
        self.assertEqual([r["original_label"] for r in result], [r[2] for r in listen.CASES])
        key = next(iter(answers))
        for bad in (dict(ballot, version="v2"), dict(ballot, extra=1),
                    dict(ballot, answers={}), dict(ballot, answers=dict(answers, other="x")),
                    dict(ballot, answers={**answers, key: "not a choice"})):
            with self.assertRaises(ValueError):
                listen.summarize(bad)
        with self.assertRaises(ValueError):
            json.loads('{"answers":{"clip":"x","clip":"y"}}', object_pairs_hook=listen.unique)
