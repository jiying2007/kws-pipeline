#!/usr/bin/env python3
"""One frozen, private POWSM nine-control inference; no labels or admission rule.

The CLI accepts only the recovered nine-control manifest. Imports are lazy:
the stdlib integrity checks and runtime-preflight never load model weights.
No automatic retry, source admission, threshold fit, TTS, or training exists.
"""

from __future__ import annotations

import argparse
import copy
import gzip
import hashlib
import importlib.metadata
import io
import json
import os
import platform
import re
import resource
import shutil
import signal
import sys
import time
import traceback
import urllib.parse
import urllib.request
import wave
from pathlib import Path


TASK_ID = "KWS-PHONETIC-INTERVENTION-R1-20261211"
FROZEN_MANIFEST_SHA256 = "d968442e15acde22e8b168429856694c832175d75a04dc4a579dbacf64ce77ff"
MODEL_REVISION = "e51d1a0ac0ebcfec6b6e79f8924ee8c1bc4f572f"
ESPNET_SOURCE_SHA = "05ad0c9925926da2a705435a6e09d2937124ec38"
ESPNET_ARCHIVE_SHA256 = "5dabc54c426bb8992b951b7dc0128b806796d74ce4a5e82f03d6e7279b9d33da"
ESPNET_TASK_SHA256 = "6a560d00d1905c665900b7bef790a338c6763e1a4b39a935da5f82b4c2a51a5e"
WEIGHT_SHA256 = "d9d56a166e5dfe3088ca2080c8c3e2eb8124827166a68cd41b673963f99c9ef8"
WEIGHT_BYTES = 1702754550
DEPENDENCY_PINS = {
    "torch": "2.11.0+cpu", "torchaudio": "2.11.0+cpu", "numpy": "2.2.6",
    "scipy": "1.15.3", "PyYAML": "6.0.2", "soundfile": "0.13.1",
    "editdistance": "0.8.1", "espnet_model_zoo": "0.1.13",
}
POLICY = {
    "device": "cpu", "dtype": "float32", "batch_size": 1,
    "seed": 0, "torch_threads": 4, "torch_interop_threads": 1,
    "use_flash_attn": False, "quantization": False,
    "sample_rate": 16000, "window_samples": 320000,
    "padding": "right_zero_pad_to_20_seconds_no_crop_no_resample",
    "prompt_token": "<na>", "language_token": "<unk>", "task_token": "<pr>",
    "decode": "full_vocab_argmax_merge_consecutive_remove_blank_only",
    "head": "final_ctc", "retain_prefix_frames": True,
    "max_model_initializations": 1, "max_encoder_forwards": 9,
}
HEX64 = re.compile(r"[0-9a-f]{64}\Z")


def canonical_bytes(value):
    return (json.dumps(value, sort_keys=True, ensure_ascii=False,
                       separators=(",", ":")) + "\n").encode("utf-8")


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def strict_json(raw):
    def object_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError("DUPLICATE_JSON_KEY")
            result[key] = value
        return result
    return json.loads(raw, object_pairs_hook=object_pairs)


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_json(path, value):
    with Path(path).open("xb") as stream:
        stream.write(canonical_bytes(value))
        stream.flush()
        os.fsync(stream.fileno())


def verify_inputs(manifest_path: Path, expected_sha256: str):
    """Verify anonymous exact-byte WAV inputs; this routine does no inference."""
    manifest_path = Path(manifest_path)
    raw = manifest_path.read_bytes()
    if not HEX64.fullmatch(expected_sha256) or sha256_bytes(raw) != expected_sha256:
        raise ValueError("INPUT_MANIFEST_SHA256_MISMATCH")
    manifest = strict_json(raw)
    if not isinstance(manifest, dict) or set(manifest) != {"schema", "task_id", "inputs"}:
        raise ValueError("INPUT_MANIFEST_UNEXPECTED_FIELDS")
    if manifest["schema"] != "kws-powsm-nine-controls-v1" or manifest["task_id"] != TASK_ID:
        raise ValueError("INPUT_MANIFEST_IDENTITY_MISMATCH")
    rows = manifest["inputs"]
    if not isinstance(rows, list) or len(rows) != 9:
        raise ValueError("INPUT_DENOMINATOR_MUST_BE_NINE")
    root = manifest_path.parent.resolve()
    pcm_rows = []
    required = {"sample_id", "path", "file_sha256", "pcm_sha256",
                "sample_rate", "sample_count", "format"}
    for index, row in enumerate(rows, 1):
        if not isinstance(row, dict) or set(row) != required:
            raise ValueError("INPUT_ROW_UNEXPECTED_FIELDS")
        sid = f"c{index:02d}"
        if row["sample_id"] != sid or row["path"] != f"inputs/{sid}.wav":
            raise ValueError("INPUT_ID_ORDER_OR_PATH_MISMATCH")
        if (row["format"] != "wav-pcm-s16le" or row["sample_rate"] != 16000
                or type(row["sample_count"]) is not int
                or not 0 < row["sample_count"] <= 320000):
            raise ValueError("INPUT_FORMAT_OR_LENGTH_MISMATCH")
        if not all(isinstance(row[k], str) and HEX64.fullmatch(row[k])
                   for k in ("file_sha256", "pcm_sha256")):
            raise ValueError("INPUT_INVALID_HASH")
        candidate = root / row["path"]
        if candidate.is_symlink() or candidate.parent.is_symlink():
            raise ValueError("INPUT_SYMLINK_REFUSED")
        if not candidate.resolve().is_relative_to(root):
            raise ValueError("INPUT_PATH_ESCAPES_ROOT")
        wav_bytes = candidate.read_bytes()
        if sha256_bytes(wav_bytes) != row["file_sha256"]:
            raise ValueError("INPUT_FILE_SHA256_MISMATCH")
        with wave.open(io.BytesIO(wav_bytes), "rb") as reader:
            if (reader.getnchannels(), reader.getsampwidth(), reader.getframerate(),
                reader.getnframes(), reader.getcomptype()) != (
                    1, 2, 16000, row["sample_count"], "NONE"):
                raise ValueError("INPUT_WAV_HEADER_MISMATCH")
            pcm = reader.readframes(reader.getnframes())
        if len(pcm) != row["sample_count"] * 2 or sha256_bytes(pcm) != row["pcm_sha256"]:
            raise ValueError("INPUT_PCM_SHA256_MISMATCH")
        pcm_rows.append(pcm)
    return manifest, pcm_rows


def claim_output(output_dir: Path):
    """Local one-shot claim. A global single-executor dispatch is also required."""
    Path(output_dir).mkdir(parents=False, exist_ok=False)


def verify_asset(path: Path, metadata: dict):
    """Check exact bytes against pinned Hub Git/LFS identity before model loading."""
    path = Path(path)
    if type(metadata.get("bytes")) is not int or metadata["bytes"] <= 0:
        raise ValueError("ASSET_EXPECTED_SIZE_INVALID")
    if metadata.get("sha256"):
        if not isinstance(metadata["sha256"], str) or not HEX64.fullmatch(metadata["sha256"]):
            raise ValueError("ASSET_EXPECTED_SHA256_INVALID")
    elif metadata.get("git_blob_sha1"):
        if (not isinstance(metadata["git_blob_sha1"], str)
                or not re.fullmatch(r"[0-9a-f]{40}", metadata["git_blob_sha1"])):
            raise ValueError("ASSET_EXPECTED_GIT_BLOB_INVALID")
    size = path.stat().st_size
    if size != metadata["bytes"]:
        raise ValueError("ASSET_SIZE_MISMATCH")
    sha = hashlib.sha256()
    git = hashlib.sha1(f"blob {size}\0".encode("ascii"))
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
            git.update(chunk)
    actual = sha.hexdigest()
    if metadata.get("sha256"):
        if actual != metadata["sha256"]:
            raise ValueError("ASSET_SHA256_MISMATCH")
    elif metadata.get("git_blob_sha1"):
        if git.hexdigest() != metadata["git_blob_sha1"]:
            raise ValueError("ASSET_GIT_BLOB_MISMATCH")
    else:
        raise ValueError("ASSET_IDENTITY_MISSING")
    return {"role": metadata["role"], "path": metadata["path"],
            "bytes": size, "sha256": actual,
            "git_blob_sha1": metadata.get("git_blob_sha1")}


def public_projection(receipt: dict):
    """No row IDs, filenames, tokens, transcripts, diagnostics, or private hashes."""
    raw_rows = receipt.get("rows", [])
    rows_valid = (isinstance(raw_rows, list) and len(raw_rows) <= 9
                  and all(isinstance(row, dict) for row in raw_rows))
    rows = list(raw_rows) if rows_valid else []
    if rows_valid:
        rows.extend({"status": "NOT_STARTED"} for _ in range(9 - len(rows)))
    allowed_status = {"STARTED", "COMPLETED", "FAILED", "BLOCKED", "UNKNOWN"}
    status = receipt.get("status")
    if not isinstance(status, str) or status not in allowed_status:
        status = "UNKNOWN"
    def count_value(key):
        value = receipt.get(key, 0)
        return value if type(value) is int and 0 <= value <= 1 else None
    initialization_attempts = count_value("model_initialization_attempts")
    initialization_returns = count_value("model_initialization_returns")
    counters_valid = (rows_valid and initialization_attempts is not None and initialization_returns is not None
                      and initialization_returns <= initialization_attempts)
    if not counters_valid:
        status = "UNKNOWN"
    complete = sum(r.get("status") == "COMPLETED" for r in rows)
    failed = sum(r.get("status") == "FAILED" for r in rows)
    not_started = sum(r.get("status") == "NOT_STARTED" for r in rows)
    return {
        "schema": "kws-powsm-public-status-v1",
        "task_id": TASK_ID,
        "status": status,
        "registered": 9,
        "started": receipt.get("started") is True,
        "returned": receipt.get("returned") is True,
        "model_initialization_attempts": initialization_attempts,
        "model_initialization_returns": initialization_returns,
        "counter_evidence_valid": counters_valid,
        "observer_calls_started": sum(r.get("forward_started") is True for r in rows) if rows_valid else None,
        "observer_calls_returned": sum(r.get("forward_returned") is True for r in rows) if rows_valid else None,
        "output_rows_completed": complete if rows_valid else None,
        "output_rows_failed": failed if rows_valid else None,
        "output_rows_not_started": not_started if rows_valid else None,
        "output_rows_unreturned": 9 - complete - failed - not_started if rows_valid else None,
        "tts_calls": 0, "fits": 0, "optimizer_updates": 0,
        "admission": "NOT_EVALUATED", "promotion_allowed": False,
    }


# Runtime and inference implementation follows below. All imports of tensor/model
# packages remain inside the functions, never in the validation path above.


def resource_snapshot(disk_path: Path):
    values = {}
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            key, rest = line.split(":", 1)
            if key in {"MemTotal", "MemAvailable"}:
                values[key] = int(rest.split()[0]) * 1024
    except (OSError, ValueError):
        pass
    available = values.get("MemAvailable", 0)
    try:
        cgroup_max = Path("/sys/fs/cgroup/memory.max").read_text().strip()
        if cgroup_max != "max":
            current = int(Path("/sys/fs/cgroup/memory.current").read_text())
            available = min(available, max(0, int(cgroup_max) - current))
    except (OSError, ValueError):
        pass
    disk_path = Path(disk_path).resolve()
    while not disk_path.exists():
        disk_path = disk_path.parent
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return {
        "platform": platform.platform(), "python": platform.python_version(),
        "cpu_count": os.cpu_count(), "ram_total_bytes": values.get("MemTotal", 0),
        "ram_available_bytes": available,
        "disk_free_bytes": shutil.disk_usage(disk_path).free,
        "process_peak_rss_bytes": usage.ru_maxrss * (1024 if sys.platform == "linux" else 1),
        "process_user_seconds": usage.ru_utime, "process_system_seconds": usage.ru_stime,
    }


def runtime_preflight(disk_path: Path):
    """Import and resource check only: zero model construction/download/forward."""
    issues = []
    versions = {}
    for package, expected in DEPENDENCY_PINS.items():
        try:
            versions[package] = importlib.metadata.version(package)
            if versions[package] != expected:
                issues.append("DEPENDENCY_PIN_MISMATCH:" + package)
        except importlib.metadata.PackageNotFoundError:
            issues.append("DEPENDENCY_MISSING:" + package)
    if sys.version_info[:2] != (3, 12):
        issues.append("PYTHON_3_12_REQUIRED")
    espnet_origin = None
    try:
        distribution = importlib.metadata.distribution("espnet")
        direct = json.loads(distribution.read_text("direct_url.json") or "{}")
        wanted = f"https://github.com/espnet/espnet/archive/{ESPNET_SOURCE_SHA}.zip"
        archive = direct.get("archive_info", {})
        archive_sha = archive.get("hashes", {}).get("sha256")
        if archive_sha is None and archive.get("hash", "").startswith("sha256="):
            archive_sha = archive["hash"].split("=", 1)[1]
        if direct.get("url") != wanted or archive_sha != ESPNET_ARCHIVE_SHA256:
            issues.append("ESPNET_SOURCE_PIN_MISMATCH")
        else:
            espnet_origin = direct
    except (importlib.metadata.PackageNotFoundError, ValueError, TypeError):
        issues.append("ESPNET_SOURCE_PIN_MISSING")
    module_hashes = {}
    if not issues:
        try:
            import logging
            logging.disable(logging.CRITICAL)
            import torch
            from espnet2.tasks.s2t_ctc import S2TTask
            from espnet2.s2t import espnet_ctc_model
            import inspect
            if torch.version.cuda is not None:
                issues.append("CPU_TORCH_BUILD_REQUIRED")
            for name, obj in (("s2t_ctc", S2TTask), ("espnet_ctc_model", espnet_ctc_model)):
                module_hashes[name] = file_sha256(inspect.getsourcefile(obj))
            if module_hashes["s2t_ctc"] != ESPNET_TASK_SHA256:
                issues.append("ESPNET_TASK_SOURCE_HASH_MISMATCH")
        except Exception as error:
            issues.append("DEPENDENCY_IMPORT_FAILED:" + type(error).__name__)
    resources = resource_snapshot(disk_path)
    if (resources["cpu_count"] or 0) < 2:
        issues.append("CPU_COUNT_BELOW_TWO")
    if resources["ram_available_bytes"] < 8 * 1024 ** 3:
        issues.append("AVAILABLE_RAM_BELOW_EIGHT_GIB")
    if resources["disk_free_bytes"] < 6 * 1024 ** 3:
        issues.append("AVAILABLE_DISK_BELOW_SIX_GIB")
    environment = sorted({(d.metadata["Name"], d.version)
                          for d in importlib.metadata.distributions()
                          if d.metadata.get("Name")})
    return {
        "schema": "kws-powsm-runtime-preflight-v1",
        "status": "READY" if not issues else "BLOCKED", "issues": issues,
        "resources": resources, "pinned_dependencies": versions,
        "all_distributions": environment, "espnet_origin": espnet_origin,
        "critical_module_sha256": module_hashes,
        "model_initializations": 0, "observer_calls": 0, "download_bytes": 0,
        "note": "Import/resource check only; not a nine-control result or free-tier entitlement check.",
    }


def verify_binding(path: Path, expected_sha256: str):
    raw = Path(path).read_bytes()
    if sha256_bytes(raw) != expected_sha256:
        raise ValueError("RUNTIME_BINDING_SHA256_MISMATCH")
    binding = strict_json(raw)
    required = {"schema", "task_id", "dispatch_id", "environment", "runtime_id",
                "source_sha", "runner_sha256", "input_manifest_sha256",
                "free_compute_verified", "paid_compute_allowed", "max_wall_seconds"}
    if not isinstance(binding, dict) or set(binding) != required:
        raise ValueError("RUNTIME_BINDING_UNEXPECTED_FIELDS")
    if (binding["schema"] != "kws-powsm-runtime-binding-v1"
            or binding["task_id"] != TASK_ID
            or binding["input_manifest_sha256"] != FROZEN_MANIFEST_SHA256
            or binding["free_compute_verified"] is not True
            or binding["paid_compute_allowed"] is not False):
        raise ValueError("RUNTIME_BINDING_NOT_AUTHORIZED")
    if binding["environment"] not in {"github-actions-public-standard", "colab-free-cpu",
                                        "kaggle-free-cpu", "dot-linux"}:
        raise ValueError("RUNTIME_ENVIRONMENT_NOT_ALLOWED")
    if not isinstance(binding["source_sha"], str) or not re.fullmatch(r"[0-9a-f]{40}", binding["source_sha"]):
        raise ValueError("RUNTIME_SOURCE_SHA_INVALID")
    if binding["runner_sha256"] != file_sha256(Path(__file__)):
        raise ValueError("RUNTIME_RUNNER_SHA256_MISMATCH")
    for key in ("dispatch_id", "runtime_id"):
        if not isinstance(binding[key], str) or not re.fullmatch(r"[A-Za-z0-9_.:-]{1,160}", binding[key]):
            raise ValueError("RUNTIME_ID_INVALID")
    if (type(binding["max_wall_seconds"]) is not int
            or not 60 <= binding["max_wall_seconds"] <= 5400):
        raise ValueError("RUNTIME_WALL_BUDGET_INVALID")
    if binding["environment"] == "github-actions-public-standard":
        if (os.environ.get("GITHUB_ACTIONS") != "true"
                or os.environ.get("RUNNER_ENVIRONMENT") != "github-hosted"
                or os.environ.get("GITHUB_RUN_ID") != binding["runtime_id"]):
            raise ValueError("GITHUB_RUNTIME_BINDING_MISMATCH")
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_bytes())
        if event.get("repository", {}).get("private") is not False:
            raise ValueError("PUBLIC_REPOSITORY_REQUIRED")
        if os.environ.get("KWS_STANDARD_RUNNER_LABEL") != "ubuntu-24.04":
            raise ValueError("STANDARD_FREE_RUNNER_LABEL_REQUIRED")
    return binding


def append_event(output: Path, event: dict):
    event = {"utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), **event}
    with (output / "events.jsonl").open("ab") as stream:
        stream.write(canonical_bytes(event))
        stream.flush()
        os.fsync(stream.fileno())


def acquire_assets(cache: Path, output: Path, allow_download: bool, receipt: dict):
    """No retries. Pin the repository revision and verify every downloaded byte."""
    lock_path = Path(__file__).with_name("powsm-assets.json")
    lock = strict_json(lock_path.read_bytes())
    if (lock.get("revision") != MODEL_REVISION or lock.get("repo_id") != "espnet/powsm_ctc"
            or lock.get("espnet_source_sha") != ESPNET_SOURCE_SHA):
        raise ValueError("ASSET_LOCK_IDENTITY_MISMATCH")
    expected_paths = {
        "config": "exp/s2t_train_conv2d_size768_e9_d9_mel80_raw_bpe40000/config.yaml",
        "normalization": "exp/s2t_stats_raw_bpe40000/train/feats_stats.npz",
        "weights": "exp/s2t_train_conv2d_size768_e9_d9_mel80_raw_bpe40000/valid.total_count.ave_5best.till70epoch.pth",
    }
    if (len(lock.get("assets", [])) != 3 or
            {x.get("role"): x.get("path") for x in lock["assets"]} != expected_paths):
        raise ValueError("ASSET_LOCK_PATHS_MISMATCH")
    # Hub metadata resolves Git blob identities for config and normalization.
    # It is read only after the anonymous input/binding/resource preflight.
    url = f"https://huggingface.co/api/models/espnet/powsm_ctc/revision/{MODEL_REVISION}?blobs=true"
    receipt["metadata_requests_started"] += 1
    append_event(output, {"phase": "asset_catalog", "state": "started"})
    with urllib.request.urlopen(url, timeout=60) as response:
        catalog_raw = response.read(4 * 1024 * 1024 + 1)
    if len(catalog_raw) > 4 * 1024 * 1024:
        raise ValueError("ASSET_CATALOG_TOO_LARGE")
    catalog = json.loads(catalog_raw)
    if catalog.get("sha") != MODEL_REVISION:
        raise ValueError("ASSET_CATALOG_REVISION_MISMATCH")
    write_json(output / "asset-catalog.json", catalog)
    metadata = []
    for item in lock["assets"]:
        matches = [s for s in catalog.get("siblings", []) if s.get("rfilename") == item["path"]]
        if len(matches) != 1:
            raise ValueError("ASSET_CATALOG_ENTRY_MISSING_OR_DUPLICATED")
        entry = matches[0]
        size = entry.get("size")
        if type(size) is not int or size <= 0 or size > item.get("max_bytes", item.get("bytes", 0)):
            raise ValueError("ASSET_CATALOG_SIZE_INVALID")
        if "bytes" in item and size != item["bytes"]:
            raise ValueError("ASSET_REGISTERED_SIZE_MISMATCH")
        lfs = entry.get("lfs") or {}
        lfs_sha = lfs.get("sha256") or lfs.get("oid")
        blob_sha = entry.get("blobId")
        if lfs_sha:
            if not HEX64.fullmatch(lfs_sha):
                raise ValueError("ASSET_LFS_IDENTITY_INVALID")
        elif not isinstance(blob_sha, str) or not re.fullmatch(r"[0-9a-f]{40}", blob_sha):
            raise ValueError("ASSET_GIT_IDENTITY_INVALID")
        if item.get("sha256") and lfs_sha != item["sha256"]:
            raise ValueError("REGISTERED_WEIGHT_IDENTITY_MISMATCH")
        metadata.append({"role": item["role"], "path": item["path"], "bytes": size,
                         "sha256": lfs_sha, "git_blob_sha1": blob_sha})
    if {a["role"] for a in metadata} != {"config", "normalization", "weights"}:
        raise ValueError("ASSET_ROLES_MISMATCH")
    cache.mkdir(parents=True, exist_ok=True)
    verified = []
    for item in metadata:
        target = cache / item["path"]
        if not target.resolve().is_relative_to(cache.resolve()) or target.is_symlink():
            raise ValueError("ASSET_PATH_INVALID")
        if not target.exists():
            if not allow_download:
                raise ValueError("ASSET_MISSING_DOWNLOAD_NOT_ENABLED")
            target.parent.mkdir(parents=True, exist_ok=True)
            temporary = target.with_suffix(target.suffix + ".partial")
            receipt["asset_downloads_started"] += 1
            append_event(output, {"phase": "asset_download", "role": item["role"], "state": "started"})
            download_url = (f"https://huggingface.co/espnet/powsm_ctc/resolve/{MODEL_REVISION}/"
                            + urllib.parse.quote(item["path"], safe="/"))
            with temporary.open("xb") as stream:
                with urllib.request.urlopen(download_url, timeout=60) as response:
                    received = 0
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        received += len(chunk)
                        receipt["download_bytes"] += len(chunk)
                        if received > item["bytes"]:
                            raise ValueError("ASSET_DOWNLOAD_EXCEEDS_REGISTERED_SIZE")
                        stream.write(chunk)
                stream.flush()
                os.fsync(stream.fileno())
            verify_asset(temporary, item)
            if target.exists():
                raise ValueError("ASSET_DESTINATION_CHANGED")
            temporary.rename(target)
            receipt["asset_downloads_returned"] += 1
            append_event(output, {"phase": "asset_download", "role": item["role"], "state": "returned"})
        verified.append(verify_asset(target, item))
    weights = next(x for x in verified if x["role"] == "weights")
    if weights["sha256"] != WEIGHT_SHA256 or weights["bytes"] != WEIGHT_BYTES:
        raise ValueError("FROZEN_WEIGHTS_MISMATCH")
    return verified, {x["role"]: cache / x["path"] for x in verified}


def load_backend(config_path: Path, weight_path: Path):
    """Exactly one construction and one strict state load. Caller verifies assets first."""
    import torch
    import yaml
    from espnet2.tasks.s2t_ctc import S2TTask
    config = yaml.safe_load(config_path.read_bytes())
    torch.manual_seed(POLICY["seed"])
    torch.set_num_threads(POLICY["torch_threads"])
    torch.set_num_interop_threads(POLICY["torch_interop_threads"])
    torch.use_deterministic_algorithms(True)
    model = S2TTask.build_model(argparse.Namespace(**config))
    state = torch.load(weight_path, map_location="cpu", weights_only=True)
    if not isinstance(state, dict) or any(not isinstance(key, str) for key in state):
        raise ValueError("EXPECTED_PLAIN_STATE_DICT")
    incompatibility = model.load_state_dict(state, strict=True)
    if incompatibility.missing_keys or incompatibility.unexpected_keys:
        raise ValueError("STRICT_WEIGHT_LOAD_INCOMPLETE")
    del state
    model.to(device="cpu", dtype=torch.float32).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    if model.blank_id != model.token_list.index("<blank>"):
        raise ValueError("BLANK_TOKEN_IDENTITY_MISMATCH")
    for symbol in ("<blank>", "<na>", "<unk>", "<pr>"):
        if model.token_list.count(symbol) != 1:
            raise ValueError("MODEL_SPECIAL_TOKEN_IDENTITY_MISMATCH")
    return model


def capture_one(model, pcm: bytes, output: Path, sample_id: str, on_forward_returned):
    """One encoder call, one final head projection, full unfiltered CTC sequence."""
    import numpy as np
    import torch
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / np.float32(32768.0)
    speech = np.pad(samples, (0, POLICY["window_samples"] - samples.size))
    prefix = torch.tensor([[model.token_list.index("<unk>"), model.token_list.index("<pr>")]],
                          dtype=torch.long)
    with torch.inference_mode():
        encoded, lengths = model.encode(
            speech=torch.from_numpy(speech).unsqueeze(0),
            speech_lengths=torch.tensor([speech.size], dtype=torch.long),
            text_prev=torch.tensor([[model.na]], dtype=torch.long),
            text_prev_lengths=torch.tensor([1], dtype=torch.long),
            prefix=prefix, prefix_lengths=torch.tensor([2], dtype=torch.long),
        )
        final_encoded = encoded[0] if isinstance(encoded, tuple) else encoded
        logits = model.ctc.ctc_lo(final_encoded[0, : int(lengths[0])])
        on_forward_returned()
        array = logits.detach().cpu().numpy().astype("<f4", copy=False)
        if (array.ndim != 2 or array.shape[0] <= 2
                or array.shape[1] != len(model.token_list) or not np.isfinite(array).all()):
            raise ValueError("INVALID_NATIVE_LOGITS")
        raw = array.tobytes(order="C")
        argmax_ids = array.argmax(axis=1).tolist()
    collapsed = [value for i, value in enumerate(argmax_ids)
                 if (i == 0 or value != argmax_ids[i - 1]) and value != model.blank_id]
    path = output / f"{sample_id}.logits.f32le.gz"
    with path.open("xb") as raw_stream:
        with gzip.GzipFile(filename="", mode="wb", fileobj=raw_stream,
                           compresslevel=6, mtime=0) as stream:
            stream.write(raw)
        raw_stream.flush()
        os.fsync(raw_stream.fileno())
    return {
        "schema": "kws-powsm-control-native-v1", "sample_id": sample_id,
        "logits": {"path": path.name, "shape": list(array.shape),
                   "dtype": "float32", "byte_order": "little", "compression": "gzip",
                   "raw_bytes": len(raw), "raw_sha256": sha256_bytes(raw),
                   "file_sha256": file_sha256(path)},
        "argmax_ids": argmax_ids, "greedy_native_ids": collapsed,
        "greedy_native_tokens": [model.token_list[x] for x in collapsed],
        "blank_id": model.blank_id, "prefix_frames": 2,
        "prefix_token_ids": prefix[0].tolist(),
        "padded_input_sample_count": POLICY["window_samples"],
        "original_input_sample_count": len(pcm) // 2,
        "decode_policy": POLICY["decode"],
        "admission": "NOT_EVALUATED",
    }


def run_once(args):
    if args.manifest_sha256 != FROZEN_MANIFEST_SHA256:
        raise ValueError("ONLY_FROZEN_NINE_CONTROLS_ARE_AUTHORIZED")
    manifest, pcm_rows = verify_inputs(args.manifest, args.manifest_sha256)
    binding = verify_binding(args.binding, args.binding_sha256)
    preflight = runtime_preflight(args.cache_dir)
    if preflight["status"] != "READY":
        raise ValueError("RUNTIME_PREFLIGHT_BLOCKED")
    # This claim must precede download, model initialization, and any native call.
    claim_output(args.output)
    start_clock = time.monotonic()
    receipt = {
        "schema": "kws-powsm-run-return-v1", "task_id": TASK_ID,
        "dispatch_id": binding["dispatch_id"], "environment": binding["environment"],
        "runtime_id": binding["runtime_id"], "runtime_binding_sha256": args.binding_sha256,
        "input_manifest_sha256": args.manifest_sha256,
        "model_revision": MODEL_REVISION, "weight_sha256": WEIGHT_SHA256,
        "started": True, "returned": False, "status": "STARTED",
        "model_initialization_attempts": 0, "model_initialization_returns": 0,
        "metadata_requests_started": 0, "asset_downloads_started": 0,
        "asset_downloads_returned": 0, "download_bytes": 0,
        "rows": [{"sample_id": r["sample_id"], "input_file_sha256": r["file_sha256"],
                  "input_pcm_sha256": r["pcm_sha256"], "status": "NOT_STARTED",
                  "forward_started": False, "forward_returned": False}
                 for r in manifest["inputs"]],
    }
    write_json(args.output / "started.json", receipt)
    append_event(args.output, {"phase": "task", "state": "started",
                               "dispatch_id": binding["dispatch_id"]})
    def alarm_handler(signum, frame):
        raise TimeoutError("REGISTERED_WALL_BUDGET_OR_SIGNAL")
    old_alarm = signal.signal(signal.SIGALRM, alarm_handler)
    old_term = signal.signal(signal.SIGTERM, alarm_handler)
    signal.alarm(binding["max_wall_seconds"])
    try:
        assets, paths = acquire_assets(args.cache_dir, args.output, args.allow_download, receipt)
        import yaml
        config = yaml.safe_load(paths["config"].read_bytes())
        if (config.get("model") != "espnet_ctc"
                or config.get("encoder") != "e_branchformer_ctc"
                or config.get("preprocessor_conf", {}).get("speech_length") != 20
                or config.get("normalize_conf", {}).get("stats_file") !=
                "exp/s2t_stats_raw_bpe40000/train/feats_stats.npz"):
            raise ValueError("FROZEN_CONFIG_ARCHITECTURE_MISMATCH")
        resolved_config = copy.deepcopy(config)
        resolved_config["normalize_conf"]["stats_file"] = str(paths["normalization"].resolve())
        resolved_config["encoder_conf"]["use_flash_attn"] = False
        resolved_config["promptencoder_conf"]["use_flash_attn"] = False
        config_path = args.output / "resolved-config.yaml"
        with config_path.open("x", encoding="utf-8") as stream:
            yaml.safe_dump(resolved_config, stream, allow_unicode=True, sort_keys=False)
        frozen = {
            "schema": "kws-powsm-frozen-run-v1", "task_id": TASK_ID,
            "binding": binding, "input_manifest_sha256": args.manifest_sha256,
            "input_manifest": manifest, "assets": assets,
            "asset_lock_sha256": file_sha256(Path(__file__).with_name("powsm-assets.json")),
            "resolved_config_sha256": file_sha256(config_path),
            "policy": POLICY, "runtime_preflight": preflight,
            "model_initializations_before_freeze": 0, "observer_calls_before_freeze": 0,
        }
        write_json(args.output / "frozen-run.json", frozen)
        receipt["frozen_run_sha256"] = file_sha256(args.output / "frozen-run.json")
        receipt["model_initialization_attempts"] = 1
        append_event(args.output, {"phase": "model_initialization", "state": "started"})
        model = load_backend(config_path, paths["weights"])
        receipt["model_initialization_returns"] = 1
        append_event(args.output, {"phase": "model_initialization", "state": "returned"})
        write_json(args.output / "token_list.json", model.token_list)
        token_ref = {"path": "token_list.json", "sha256": file_sha256(args.output / "token_list.json")}
        receipt["token_list"] = token_ref
        receipt["blank_id"] = model.blank_id
        for row, pcm in zip(receipt["rows"], pcm_rows):
            row["status"] = "STARTED"
            row["forward_started"] = True
            append_event(args.output, {"phase": "observer", "sample_id": row["sample_id"], "state": "started"})
            def native_returned():
                row["forward_returned"] = True
                append_event(args.output, {"phase": "observer", "sample_id": row["sample_id"], "state": "returned"})
            native = capture_one(model, pcm, args.output, row["sample_id"], native_returned)
            native.update({"input_file_sha256": row["input_file_sha256"],
                           "input_pcm_sha256": row["input_pcm_sha256"], "token_list": token_ref})
            result_path = args.output / f"{row['sample_id']}.result.json"
            write_json(result_path, native)
            row["output"] = {"path": result_path.name, "sha256": file_sha256(result_path)}
            row["status"] = "COMPLETED"
        receipt["status"] = "COMPLETED"
    except BaseException as error:
        for row in receipt["rows"]:
            if row["status"] == "STARTED":
                row["status"] = "FAILED"
        receipt["status"] = "FAILED"
        receipt["failure_class"] = type(error).__name__
        # Private only; public logs/projection never receive native text or traces.
        with (args.output / "failure-private.txt").open("x", encoding="utf-8") as stream:
            traceback.print_exc(file=stream)
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, old_alarm)
        signal.signal(signal.SIGTERM, old_term)
        receipt["returned"] = True
        receipt["elapsed_wall_seconds"] = time.monotonic() - start_clock
        receipt["resources_at_return"] = resource_snapshot(args.output)
        write_json(args.output / "returned.json", receipt)
        projection = public_projection(receipt)
        write_json(args.output / "public-status.json", projection)
        append_event(args.output, {"phase": "task", "state": "returned", "status": receipt["status"]})
    return projection


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("runtime-preflight", "preflight", "run"):
        child = commands.add_parser(name)
        child.add_argument("--cache-dir", type=Path, required=True)
        if name != "run":
            child.add_argument("--report", type=Path, required=True)
        if name != "runtime-preflight":
            child.add_argument("--manifest", type=Path, required=True)
            child.add_argument("--manifest-sha256", required=True)
        if name == "run":
            child.add_argument("--binding", type=Path, required=True)
            child.add_argument("--binding-sha256", required=True)
            child.add_argument("--output", type=Path, required=True)
            child.add_argument("--allow-download", action="store_true")
    args = parser.parse_args(argv)
    os.environ["OMP_NUM_THREADS"] = str(POLICY["torch_threads"])
    os.environ["MKL_NUM_THREADS"] = str(POLICY["torch_threads"])
    try:
        if args.command == "run":
            projection = run_once(args)
            print(json.dumps(projection, sort_keys=True))
            return 0 if projection["status"] == "COMPLETED" else 1
        if args.command == "preflight":
            if args.manifest_sha256 != FROZEN_MANIFEST_SHA256:
                raise ValueError("ONLY_FROZEN_NINE_CONTROLS_ARE_AUTHORIZED")
            verify_inputs(args.manifest, args.manifest_sha256)
        report = runtime_preflight(args.cache_dir)
        write_json(args.report, report)
        print(json.dumps({"schema": report["schema"], "status": report["status"],
                          "model_initializations": 0, "observer_calls": 0,
                          "download_bytes": 0}, sort_keys=True))
        return 0 if report["status"] == "READY" else 2
    except Exception:
        # Deliberately omit exception messages: paths or diagnostics can be private.
        claimed = args.command == "run" and args.output.exists()
        print(json.dumps({"status": "UNKNOWN_CONSUMED" if claimed else "BLOCKED",
                          "started": claimed, "returned": False,
                          "model_initializations": None if claimed else 0,
                          "observer_calls": None if claimed else 0,
                          "download_bytes": None if claimed else 0}, sort_keys=True))
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
