"""Reproduce the local IFORD model build and offline simulation in a new folder."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

TOOLS = Path(__file__).resolve().parent
CONFIG = TOOLS.parents[1] / "configs/research/npu-iford-ctc.ini"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_output(code, log, path):
    if code or re.search(r"\[(?:error|fatal)\]|\bdilation limit\b|Traceback \(most recent", log, re.I):
        raise RuntimeError("vendor step failed: " + path.name)
    if not path.is_file() or not path.stat().st_size:
        raise RuntimeError("missing artifact: " + path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sdk", "data", "packed", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    sdk, data, packed, output = [p.resolve() for p in (args.sdk, args.data, args.packed, args.output)]
    if output.exists():
        parser.error("use a new output directory")
    # This SDK builds shell command strings internally.
    if any(not re.fullmatch(r"[A-Za-z0-9_./+-]+", str(p))
           for p in (sdk, packed, data, output, TOOLS, CONFIG, sys.executable)):
        parser.error("SDK needs plain local paths")
    reference = packed / "ctc.packed.onnx"
    source = json.loads((packed / "ptq.json").read_bytes())
    if (not source["packed"] or source["arms"]["ctc"]["fp32_sha256"] != digest(reference)):
        raise ValueError("wrong reference graph")
    convert = sdk / "Scripts/ConvertTool/ConvertTool.py"
    compiler = sdk / "Scripts/calibrator/compiler.py"
    hashes = {p.name: digest(p) for p in (reference, convert, compiler, CONFIG,
              TOOLS/"npu_lower.py", TOOLS/"npu_iford.py", Path(__file__), data/"catalog.json")}
    env = dict(os.environ, SGS_IPU_DIR=str(sdk), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION="python", PYTHONDONTWRITEBYTECODE="1")
    env.pop("IPU_TOOL", None)
    for key, prefix in (("PYTHONPATH", [sdk/"Scripts"]),
                        ("LD_LIBRARY_PATH", [sdk/"libs/x86_64", sdk/"libs/x86_32"])):
        env[key] = os.pathsep.join([str(p) for p in prefix] + ([env[key]] if env.get(key) else []))
    sim = [TOOLS/"npu_iford.py", "--data", data, "--reference", reference]
    steps = [
        ("compact.onnx", [TOOLS/"npu_lower.py", "--model", reference, "--output", "compact.onnx"]),
        ("compact_float.sim", [convert, "onnx", "--soc_version", "iford", "--model_file",
                               output/"compact.onnx", "--input_config", CONFIG,
                               "--output_file", output/"compact_float.sim"]),
        ("compact_fixed.sim", sim + ["--phase", "float", "--model", "compact_float.sim",
                                     "--report", "float.json", "--calibrate", "compact_fixed.sim"]),
        ("compact.img", [compiler, "--soc_version", "iford", "-m", "compact_fixed.sim",
                         "--input_config", CONFIG, "-o", "compact.img"]),
        ("offline.json", sim + ["--phase", "offline", "--model", "compact.img", "--report", "offline.json"]),
    ]
    if args.dry_run:
        print(json.dumps(dict(inputs=hashes, planned=[name for name,_ in steps])))
        return
    output.mkdir(parents=True)
    for name, command in steps:
        result = subprocess.run([sys.executable, "-B", *map(str, command)], cwd=output, env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        log = result.stdout.decode("utf8", errors="replace")
        (output / (name+".log")).write_text(log)
        verify_output(result.returncode, log, output/name)
        hashes[name] = digest(output/name)
        print(name, hashes[name], flush=True)
    hashes["float.json"] = digest(output/"float.json")
    (output/"artifacts.json").write_text(json.dumps(hashes, indent=2, sort_keys=True)+"\n")


if __name__ == "__main__":
    main()
