import unittest

from tools.codex_assets import pcr02_r1_room_transfer as transfer


class RoomTransfer(unittest.TestCase):
    def test_split_requires_complete_exact_sources(self):
        clean = {"a": (2, b"a")}
        first = ("group", 0, 2, b"a", "accepted")
        second = ("group", 1, 0, b"b", "rejected")
        self.assertEqual(list(transfer.sources(clean, [first, second])), [second])
        for cases in ([second], [first, first], [first, second, second],
                      [("g", 0, 1, b"a", "accepted")],
                      [first, ("g", 3, 0, b"x", "unknown")]):
            with self.assertRaises(ValueError):
                list(transfer.sources(clean, cases))

    def test_seed_independent_of_order(self):
        keys = [(p, t) for p in (b"a", b"b") for t in (0, 1)]
        first = {key: transfer.scene_seed(*key) for key in keys}
        self.assertEqual(first, {key: transfer.scene_seed(*key) for key in reversed(keys)})
        self.assertEqual(len(set(first.values())), 4)

    def test_change_is_not_always_a_recovery(self):
        hit = (2, 720, 6000)
        new = (2, 720, 6480)
        self.assertEqual(transfer.metrics(2, [], [hit])["gain"], 1)
        self.assertEqual(transfer.metrics(0, [], [hit])["added"], 1)
        change = transfer.metrics(2, [hit], [new])
        self.assertEqual((change["changed"], change["gain"]), (1, 0))
        duplicate = transfer.metrics(2, [hit], [hit, hit])
        self.assertEqual((duplicate["loss"], duplicate["wrong_multiple"],
                          duplicate["added_events"]), (1, 1, 1))
