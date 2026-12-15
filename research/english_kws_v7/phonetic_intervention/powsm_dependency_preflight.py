#!/usr/bin/env python3
"""Record an actual free CPU dependency check without loading any model."""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shutil
import time


TASK = "KWS-R1-POWSM-CPU-DEPENDENCY-PREFLIGHT-20261215"
ESPNET_REVISION = "05ad0c9925926da2a705435a6e09d2937124ec38"


def write_new(path: Path, value: dict) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())


def resources(path: Path) -> dict:
    memory = {}
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith(("MemTotal:", "MemAvailable:")):
            key, value, _ = line.split()
            memory[key.rstrip(":") + "_bytes"] = int(value) * 1024
    return {
        "cpu_count": os.cpu_count(),
        "memory": memory,
        "free_disk_bytes": shutil.disk_usage(path).free,
        "platform": platform.platform(),
        "python": platform.python_version(),
        "runner_environment": os.environ.get("RUNNER_ENVIRONMENT"),
        "runner_os": os.environ.get("RUNNER_OS"),
        "runner_arch": os.environ.get("RUNNER_ARCH"),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("start", "finish"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    if args.stage == "start":
        if os.environ.get("GITHUB_REPOSITORY") != "jiying2007/kws-pipeline":
            raise RuntimeError("This preflight is scoped to the registered repository")
        if os.environ.get("RUNNER_ENVIRONMENT") != "github-hosted":
            raise RuntimeError("Expected a standard GitHub-hosted runner")
        if os.environ.get("KWS_PUBLIC_STANDARD_RUNNER") != "true":
            raise RuntimeError("Public standard-runner condition not confirmed")
        info = resources(args.output)
        write_new(args.output / "started.json", {
            "task_id": TASK,
            "started_unix": time.time(),
            "source_sha": os.environ.get("GITHUB_SHA"),
            "run_id": os.environ.get("GITHUB_RUN_ID"),
            "run_attempt": os.environ.get("GITHUB_RUN_ATTEMPT"),
            "source_revision": ESPNET_REVISION,
            "resources": info,
            "scope": "dependency installation and import only",
            "model_downloads": 0,
            "model_initializations": 0,
            "acoustic_forwards": 0,
            "private_audio_loaded": False,
        })
        return 0

    start = json.loads((args.output / "started.json").read_text())
    result = {
        "task_id": TASK,
        "started_sha256": hashlib.sha256((args.output / "started.json").read_bytes()).hexdigest(),
        "elapsed_seconds": time.time() - start["started_unix"],
        "resources": resources(args.output),
        "status": "DEPENDENCY_IMPORT_FAILED",
        "model_downloads": 0,
        "model_initializations": 0,
        "acoustic_forwards": 0,
        "private_audio_loaded": False,
        "model_runtime_verified": False,
        "imports": [],
        "installed_versions": {},
    }
    failure = None
    try:
        if os.environ.get("KWS_PREVIOUS_JOB_STATUS") != "success":
            raise RuntimeError("A dependency installation or source checkout step failed")
        expected = {
            "torch": "2.11.0+cpu", "torchaudio": "2.11.0+cpu",
            "numpy": "2.2.6", "scipy": "1.15.3", "PyYAML": "6.0.2",
            "soundfile": "0.13.1", "editdistance": "0.8.1",
            "espnet_model_zoo": "0.1.13",
        }
        for package, version in expected.items():
            actual = importlib.metadata.version(package)
            result["installed_versions"][package] = actual
            if actual != version:
                raise RuntimeError("A direct dependency differs from its frozen version")
        result["installed_versions"]["espnet"] = importlib.metadata.version("espnet")
        for name in ("torch", "torchaudio", "numpy", "yaml", "soundfile", "espnet2.tasks.s2t_ctc"):
            module = importlib.import_module(name)
            location = Path(module.__file__)
            result["imports"].append({"module": name, "source_sha256": hashlib.sha256(location.read_bytes()).hexdigest()})
        result["status"] = "DEPENDENCY_IMPORT_PASSED_NO_MODEL_EXECUTION"
    except Exception as exc:
        failure = exc
        result["error_type"] = type(exc).__name__
        result["error"] = str(exc)[:1200]
    result["returned_unix"] = time.time()
    write_new(args.output / "returned.json", result)
    print(json.dumps({key: result[key] for key in ("task_id", "status", "model_downloads", "model_initializations", "acoustic_forwards")}))
    return int(failure is not None)


if __name__ == "__main__":
    raise SystemExit(main())
