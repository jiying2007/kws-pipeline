"""Record import-only checks in the actual R40 verifier and encoder interpreters.

This loads no weights, starts no source/observer/model call, and reads no design.
The completed receipt is required before the prospective protocol is prepared.
"""
import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from r40_formal.common import preflight_receipt, write


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("verifier-python", "encoder-python", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    receipt = preflight_receipt(args.verifier_python, args.encoder_python)
    write(args.output, receipt)
    print(json.dumps(receipt, sort_keys=True))


if __name__ == "__main__":
    main()
