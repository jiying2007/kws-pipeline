"""Offline checks using synthetic dynamic symbols and dependency graphs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from tools.codex_assets.pcr02_stage_audit import closure, resolve, symbols


class StageAudit(unittest.TestCase):
    def test_versioned_symbols(self):
        required, provided = symbols([
            b"1: 0 0 FUNC GLOBAL DEFAULT UND f@V1 (2)",
            b"2: 0 0 FUNC GLOBAL DEFAULT 10 f@@V2",
            b"3: 0 0 FUNC WEAK DEFAULT UND optional",
            b"4: 0 0 FUNC GLOBAL HIDDEN 10 hidden",
            b"5: 0 0 FUNC GLOBAL PROTECTED 10 g@V1",
        ])
        self.assertEqual(required, {b"f@V1"})
        self.assertEqual(provided, {b"f", b"f@V2", b"g@V1"})

    def test_link_boundaries(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            lib = root / "lib"
            lib.mkdir()
            (root / "other").touch()
            (lib / "external").symlink_to(root / "other")
            for path in ("external", "../other", "missing"):
                with self.assertRaises(ValueError):
                    resolve(path, [lib])

    def test_transitive_and_missing_provider(self):
        with TemporaryDirectory() as directory:
            root = Path(directory).resolve()
            app, system = root / "app", root / "system"
            app.mkdir()
            system.mkdir()
            exe, dependency, loader = root / "test", app / "a.so", system / "ld-linux-armhf.so.3"
            dependency.touch()
            loader.touch()
            cache = {
                exe: ("", ["a.so"], {b"f"}, set(), True, False),
                dependency: ("", ["ld-linux-armhf.so.3"], {b"g@V1"}, {b"f"}, False, False),
                loader: ("", [], set(), {b"g@V1"}, False, False),
            }
            result = closure(exe, [app, system], "", cache)
            self.assertEqual(result, dict(libraries=2, required_symbols=2))
            cache[loader][3].clear()
            with self.assertRaisesRegex(ValueError, "unmatched symbols"):
                closure(exe, [app, system], "", cache)
