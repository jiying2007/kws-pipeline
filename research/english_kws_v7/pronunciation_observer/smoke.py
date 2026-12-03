"""Test the offline observer's numerical layout and CLI without trained weights."""
import itertools
import json
import subprocess
import sys
import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

import encoder
import readout


class ObserverSmoke(unittest.TestCase):
    def test_occupancy_matches_enumerated_paths(self):
        # Enumerate every path for two single-phone groups with an intervening blank.
        logits = np.zeros((5, 51))
        logits[:, 9] = [2, 1, -1, 0, -1]
        logits[:, 36] = [-1, 0, 1, 2, 0]
        mass = np.zeros((2, len(logits)))
        for path in itertools.product(range(5), repeat=len(logits)):
            if path[0] not in (0, 1) or path[-1] not in (3, 4):
                continue
            if any(b-a not in (0, 1) and (a,b)!=(1,3) for a,b in zip(path,path[1:])):
                continue
            value = np.exp(sum(logits[t, (47,9,47,36,47)[s]] for t,s in enumerate(path)))
            for t,s in enumerate(path):
                if s in (1, 3):
                    mass[s//2, t] += value
        mass /= mass.sum(axis=1, keepdims=True)
        np.testing.assert_allclose(encoder.occupancy(logits, ((9,), (36,))), mass)

    def test_open_and_named_competition(self):
        features = np.zeros((3, 15, 768), dtype=np.float32)
        n = len(readout.CLASSES)
        model = dict(weights=np.zeros((features.size, n+len(readout.PAIRS))),
                     bias=np.zeros(n+len(readout.PAIRS)), mix=np.array(0.0), thresholds=np.zeros(8))
        model['bias'][8] = 2
        self.assertEqual(readout.predict(model, features)['prediction'], 'OTHER')
        model['bias'][0] = 4
        result = readout.predict(model, features)
        self.assertEqual(result['prediction'], readout.NAMES[0])
        model['thresholds'][0] = result['margin']
        self.assertEqual(readout.predict(model, features)['prediction'], 'OTHER')

    def test_short_wav_from_external_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with wave.open(str(root/'short.wav'), 'wb') as stream:
                stream.setparams((1, 2, 16000, 0, 'NONE', 'not compressed'))
                stream.writeframes(bytes(3200))
            cli = Path(__file__).with_name('score_wav.py').resolve()
            result = subprocess.run([sys.executable, '-B', str(cli), 'encoder', 'readout.npz', 'short.wav'],
                                    cwd=root, capture_output=True, check=True, text=True)
        self.assertEqual(json.loads(result.stdout), dict(prediction='OTHER', reason='insufficient_frames'))


if __name__ == '__main__':
    unittest.main()
