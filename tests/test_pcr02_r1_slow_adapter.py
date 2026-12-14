"""Callback accounting for the isolated slow-retry ARM business driver."""
import json
import subprocess
import unittest

from tools.codex_assets.pcr02_r1_slow_adapter import timeline


class AdapterTimeline(unittest.TestCase):
    def test_tail_and_callback_pairing(self):
        data = json.dumps(dict(rlt=[dict(keyword="小窝小窝", slot=0, confidence=-1.0)],
                               engine="kws")).encode()
        log = b"hit_block=100\nforwarded=129120 hits=1 posts=1\n"

        def read(stderr, rc=0):
            return timeline(subprocess.CompletedProcess([], rc, data, stderr), 129120)

        self.assertEqual(read(log), [(2, 100)])
        for bad in (log.replace(b"100", b"101"), log.replace(b"100", b"100=2"),
                    log.replace(b"posts=1", b"posts=0"), log + b"forwarded=0 hits=0 posts=0\n",
                    log + b"hit_block=100\n", log.split(b"\n", 1)[1]):
            with self.assertRaises(ValueError):
                read(bad)
        with self.assertRaises(ValueError):
            read(log, 3)

    def test_disabled_requires_forwarding(self):
        result = subprocess.CompletedProcess([], 0, b"", b"forwarded=1280 hits=0 posts=0\n")
        self.assertEqual(timeline(result, 1280), [])
        with self.assertRaises(ValueError):
            timeline(result, 2560)
