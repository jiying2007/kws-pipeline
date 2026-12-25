#!/usr/bin/env python3
"""Export IFORD frozen slot tables from gate49 npz info into JSON.

  python3 plan/extract_iford_spans.py \
      --ref-dir build/iford-gate49 --out-dir build/baseline-56/spans

Each npz file <suite>-<part>.npz carries an `info` JSON string whose
`spans` field is the frozen list of [start_block, end_block, label, pcm].
Needs numpy; the harness itself stays standard-library only.
"""
from __future__ import annotations

import argparse
import json
import pathlib

SUITES = ("repeat", "clean", "overlap", "background",
          "speech", "transfer", "mixed")


def extract_one(npz_path: pathlib.Path, out_path: pathlib.Path,
                suite: str) -> dict:
    import numpy as np

    with np.load(npz_path, allow_pickle=True) as src:
        info = json.loads(str(src["info"]))
    spans = info.get("spans")
    if not isinstance(spans, list) or not spans:
        raise ValueError(f"{npz_path}: missing spans")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "schema": "iford-spans-v1",
        "suite": suite,
        "source": str(npz_path),
        "pcm": info.get("pcm"),
        "slots": spans,
        "names": info.get("names", []),
    }
    out_path.write_text(
        json.dumps(data, ensure_ascii=False, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return data


def extract_all(ref_dir: pathlib.Path, out_dir: pathlib.Path,
                suites: tuple[str, ...] = SUITES, part: int = 0) -> dict:
    result = {}
    for suite in suites:
        source = ref_dir / f"{suite}-{part}.npz"
        result[suite] = extract_one(source, out_dir / f"{suite}.json", suite)
    return result


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ref-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--suites", default=",".join(SUITES))
    parser.add_argument("--part", type=int, default=0)
    args = parser.parse_args(argv)
    suites = tuple(item.strip() for item in args.suites.split(",") if item.strip())
    data = extract_all(pathlib.Path(args.ref_dir), pathlib.Path(args.out_dir),
                       suites, args.part)
    print(json.dumps({
        "schema": "iford-span-extraction-v1",
        "suites": {name: len(item["slots"]) for name, item in data.items()},
    }, ensure_ascii=False, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
