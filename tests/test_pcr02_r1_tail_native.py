import unittest
from unittest.mock import patch

from tools.codex_assets import pcr02_r1_tail_native as tail


class NativeTailTest(unittest.TestCase):
    def test_cut_is_first_whole_block_at_or_after_clip_end(self):
        self.assertEqual([tail.aligned(n) for n in (639, 640, 641)], [640, 640, 1280])
        pcm = b"ab"*3000
        self.assertEqual(tail.recovery_input(pcm, 1280), pcm[:2560]+bytes(38400)+pcm)
        for cut in (0, 1, 639, 1281, 3200):
            with self.assertRaises(ValueError):
                tail.recovery_input(pcm, cut)

    def test_reset_preserves_only_already_delivered_events(self):
        for block in (1, 2):
            original = b"ab"*960
            full = original + bytes(7680)
            prior = [(2, 1)] if block == 1 else []
            control = [(2, block+30)]
            modes = ["scene", "continuous", "eof", "pause", "toggle", "restart"]
            with patch.object(tail, "host", side_effect=[[(2, block)], [], prior, control, control+[(2, 94)]]), \
                    patch.object(tail.native, "native") as driver:
                row = tail.check("exe", "driver", 32, 2, original, modes, original)
            self.assertEqual(row["before_cut"], block == 1)
            self.assertEqual(driver.call_count, 6)
            self.assertEqual(driver.call_args_list[0].args, ("driver", full, [(2, block)], "--scene", "2560"))
            self.assertEqual(driver.call_args_list[2].args, ("driver", original, []))
            for call, mode in zip(driver.call_args_list[3:], modes[3:]):
                self.assertEqual(call.args[2:], (prior+[(2, block+32), (2, 96)], "--"+mode, "2560"))
                self.assertEqual(call.args[1], tail.recovery_input(full, 1280)+bytes(40320)+full)

    def test_absent_repeat_does_not_remove_recovery_requirement(self):
        original = bytes(1920)
        for last in ([], [(2, 94)]):
            with patch.object(tail, "host", side_effect=[[(2, 3)], [], [], [], last]), \
                    patch.object(tail.native, "native") as driver:
                if last:
                    row = tail.check("exe", "driver", 32, 2, original, ["pause"], original)
                    self.assertEqual(row["repeat"], [])
                    self.assertEqual(driver.call_args.args[2], [(2, 96)])
                else:
                    with self.assertRaisesRegex(ValueError, "recovery"):
                        tail.check("exe", "driver", 32, 2, original, ["pause"], original)
                    driver.assert_not_called()

    def test_changed_prefix_or_repeat_fails_before_driver(self):
        for outputs in ([[(1, 3)], [(1, 0)]], [[(1, 3)], [], [(1, 1)]],
                        [[(1, 3)], [], [], [(2, 34)]]):
            with patch.object(tail, "host", side_effect=outputs), \
                    patch.object(tail.native, "native") as driver, self.assertRaises(ValueError):
                tail.check("exe", "driver", 31, 1, bytes(2560), ["pause"], bytes(2560))
            driver.assert_not_called()
