"""CI entry point: synthetic-array/request/decoder tests; zero neural work."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from research.english_kws_v7.weak_phone.test_no_model import CodecTests, DecoderTests, RequestTests


if __name__ == "__main__":
    unittest.main(verbosity=2)
