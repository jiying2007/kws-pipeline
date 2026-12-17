"""Exercise the real PCR02 dispatch queue without the private host transport."""
import os
from pathlib import Path
import subprocess
import tempfile
import unittest


class CaptureDispatchTest(unittest.TestCase):
    def test_legacy_and_stamped_delivery(self):
        source = (Path(__file__).resolve().parents[1] / "integration" / "pcr02"
                  / "capture_dispatch_test.cpp")
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / "capture_dispatch_test"
            subprocess.run(
                [os.environ.get("CXX", "c++"), "-std=c++17", "-pthread",
                 "-O2", "-Wall", "-Wextra", "-Werror", source, "-o", binary],
                check=True, timeout=60,
            )
            subprocess.run([binary], check=True, timeout=20, cwd=directory)


if __name__ == "__main__":
    unittest.main()
