"""Verify retained candidate artifacts and materialize an isolated F20 SDK overlay."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import shutil


ROOT = Path(__file__).resolve().parents[2]
STAGE = ROOT / "integration/amlogic/stage_r1"
RECORD = ROOT / "research/f20-stage-v479/manifest.json"


def verify(root: Path, files: dict) -> None:
    for name, expected in files.items():
        path = (root / name).resolve()
        if root.resolve() not in path.parents or not path.is_file():
            raise ValueError(f"Missing or unsafe artifact: {name}")
        actual = sha256(path.read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError(f"SHA-256 mismatch: {name}")


def materialize(output: Path, variant: str) -> None:
    output.mkdir(parents=True, exist_ok=False)
    for name in ("amlogic", "common"):
        shutil.copytree(ROOT / "integration" / name, output / "integration" / name)
    shutil.copytree(ROOT / "src", output / "src")
    shutil.copytree(ROOT / "include", output / "include")
    for name in ("tools/codex_assets/amlogic_r1_adapt_cli.py", "tools/gen_parameter_limits.py",
                 "configs/parameter-contract.json"):
        dest = output / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, dest)
    sdk = output / "integration/amlogic"
    overlay = sdk / "stage_r1"
    for name in ("r1_adla_stream.c", "r1_sherpa_delivery.c"):
        shutil.copyfile(overlay / name, sdk / name)
    shutil.copyfile(overlay / "r1_candidate_merge.c", output / "integration/common/r1_candidate_merge.c")
    shutil.copyfile(overlay / variant / "r1_sherpa_gate.c", sdk / "r1_sherpa_gate.c")
    shutil.copyfile(overlay / variant / "gate-contract.c", sdk / "test_sherpa_gate.c")
    with (sdk / "CMakeLists.txt").open("a", encoding="utf-8") as build:
        build.write('\ninclude("${CMAKE_CURRENT_SOURCE_DIR}/stage_r1/candidate.cmake")\n')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("v477", "v479"), default="v477")
    action = parser.add_mutually_exclusive_group(required=True)
    action.add_argument("--verify", action="store_true", help="verify checked-in data, sources and model weights")
    action.add_argument("--bundle", type=Path, help="verify an authorized, locally assembled runtime kit")
    action.add_argument("--materialize", type=Path, help="assemble sources in a new disposable directory")
    args = parser.parse_args()
    try:
        record = json.loads(RECORD.read_text(encoding="utf-8"))
        verify(ROOT, record["git_files"])
        if args.bundle:
            verify(args.bundle, record["runtime_kit"])
        if args.materialize:
            materialize(args.materialize.resolve(), args.variant)
        print(json.dumps({"status": "verified", "stage": record["stage"], "variant": args.variant,
                          "runtime_kit_checked": args.bundle is not None}, ensure_ascii=False))
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"{error}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
