"""Receive frozen local inputs in a real Actions job, then admit candidate snapshots.

This receiver does not supply the local-to-runner transport. Its checked-in plan
is disabled with ingress UNBOUND. It never invents a source run or uploads the
private full packet. Only separately staged TRAIN/DEV snapshots may be uploaded.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil
import stat
import subprocess
import sys
from types import SimpleNamespace
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "training"))
sys.path.insert(0, str(ROOT / "research/english_kws_v7"))
import english_kws_dual_track_v7_train as trainer
import english_kws_v7_voxcpm_packet as packet_builder
import english_kws_v7_r13_bridge as bridge

REPO = "jiying2007/kws-data"
WORKFLOW = ".github/workflows/english-kws-v7-custody.yml"
PLAN = ROOT / "configs/research/english-kws-v7-custody-plan.json"
MAX_ARCHIVE = 2 * 1024 ** 3
MAX_EXPANDED = 4 * 1024 ** 3
MAX_MEMBER = 64 * 1024 ** 2
MAX_MEMBERS = 12000
CODE_FILES = (
    "automation/english_kws_v7_custody.py",
    "automation/english_kws_dual_track_v7_admit.py",
    "training/english_kws_dual_track_v7_train.py",
    "training/english_kws_dual_track_v7_silver.py",
    "research/english_kws_v7/english_kws_v7_final_ipa.py",
    "research/english_kws_v7/english_kws_v7_r13_bridge.py",
    "research/english_kws_v7/english_kws_v7_voxcpm_packet.py",
)

need = trainer.need
read = trainer.read_json
sha = trainer.sha
digest = trainer.is_digest


def file_pin(path, limit=MAX_ARCHIVE):
    path = Path(path)
    need(path.is_file() and not any(p.is_symlink() for p in (path, *path.parents)), "REGULAR_CUSTODY_FILE")
    size = path.stat().st_size
    need(0 < size <= limit, "BOUNDED_CUSTODY_FILE")
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 ** 2), b""):
            h.update(block)
    return {"bytes": size, "sha256": h.hexdigest()}


def published_code(commit, pins):
    need(subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip() == commit,
         "EXACT_PUBLISHED_PIPELINE_CHECKOUT")
    subprocess.run(["git", "-C", str(ROOT), "merge-base", "--is-ancestor", commit, "origin/main"], check=True)
    for name, pin in pins.items():
        tracked = subprocess.check_output(["git", "-C", str(ROOT), "show", commit + ":" + name])
        need(sha(tracked) == file_pin(ROOT / name, MAX_MEMBER)["sha256"] == pin,
             "PUBLISHED_PIPELINE_BYTES:" + name)


def validate_plan(plan):
    need(set(plan) == {"schema", "repository", "workflow_path", "enabled", "status", "next_main_before",
                      "pipeline_commit", "code_pins", "ingress", "source_registration_sha256",
                      "source_registration_ref", "training_authority", "promotion_allowed"}
         and plan["schema"] == "kws-v7-real-custody-plan-v1" and plan["repository"] == REPO
         and plan["workflow_path"] == WORKFLOW and type(plan["enabled"]) is bool
         and plan["training_authority"] is False and plan["promotion_allowed"] is False,
         "EXACT_CUSTODY_PLAN")
    ingress = plan["ingress"]
    need(isinstance(ingress, dict) and set(ingress) == {"status", "kind", "archive", "inventory_sha256"},
         "CUSTODY_INGRESS_IDENTITY")
    if not plan["enabled"]:
        need(plan["status"] == "WAITING_FOR_AUTHORIZED_INPUT" and ingress == {
                "status": "UNBOUND", "kind": None, "archive": None, "inventory_sha256": None}
             and all(plan[k] is None for k in ("next_main_before", "pipeline_commit",
                                              "source_registration_sha256", "source_registration_ref"))
             and plan["code_pins"] == {}, "EXACT_DISABLED_CUSTODY_PLAN")
        return plan
    need(plan["status"] == "READY_FOR_CUSTODY" and ingress["status"] == "BOUND"
         and ingress["kind"] == "reviewed-runner-file-v1"
         and isinstance(ingress["archive"], dict) and set(ingress["archive"]) == {"sha256", "bytes"}
         and digest(ingress["archive"]["sha256"]) and type(ingress["archive"]["bytes"]) is int
         and 0 < ingress["archive"]["bytes"] <= MAX_ARCHIVE and digest(ingress["inventory_sha256"])
         and digest(plan["source_registration_sha256"])
         and all(re.fullmatch(r"[a-f0-9]{40}", str(plan[k])) for k in ("next_main_before", "pipeline_commit"))
         and re.fullmatch(r"[a-f0-9]{40}:research/[^\s]+", str(plan["source_registration_ref"]))
         and set(plan["code_pins"]) == set(CODE_FILES)
         and all(digest(value) for value in plan["code_pins"].values()), "BOUND_CUSTODY_INPUT_REQUIRED")
    return plan


def api_get(path):
    """Use only the job's normal read-scoped token, never runner artifact credentials."""
    need(path.startswith("/") and "?" not in path and ".." not in path, "FIXED_GITHUB_API_PATH")
    token = os.environ.get("GH_TOKEN")
    need(bool(token), "JOB_READ_TOKEN_REQUIRED")
    request = urllib.request.Request("https://api.github.com/repos/" + REPO + path,
        headers={"Authorization": "Bearer " + token, "Accept": "application/vnd.github+json",
                 "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "kws-v7-custody"})
    with urllib.request.urlopen(request, timeout=45) as response:
        raw = response.read(4 * 1024 ** 2 + 1)
    need(len(raw) <= 4 * 1024 ** 2, "BOUNDED_GITHUB_METADATA")
    return json.loads(raw, object_pairs_hook=trainer.unique_pairs)


def actual_job(plan, *, env=None, event=None, api=api_get):
    """Authenticate the running job before opening even the input archive."""
    validate_plan(plan)
    need(plan["enabled"] is True, "CUSTODY_DISABLED_INPUT_TRANSPORT_UNBOUND")
    env = os.environ if env is None else env
    expected = {"GITHUB_ACTIONS": "true", "GITHUB_REPOSITORY": REPO, "GITHUB_EVENT_NAME": "push",
                "GITHUB_REF": "refs/heads/main", "GITHUB_RUN_ATTEMPT": "1", "GITHUB_JOB": "custody",
                "GITHUB_WORKFLOW_REF": REPO + "/" + WORKFLOW + "@refs/heads/main"}
    need(all(env.get(k) == v for k, v in expected.items()), "FIRST_MAIN_CUSTODY_JOB_ONLY")
    head, run = env.get("GITHUB_SHA", ""), env.get("GITHUB_RUN_ID", "")
    need(re.fullmatch("[a-f0-9]{40}", head) and re.fullmatch("[1-9][0-9]*", run), "ACTUAL_CUSTODY_IDS")
    event = read(env["GITHUB_EVENT_PATH"]) if event is None else event
    need(event.get("before") == plan["next_main_before"] and event.get("after") == head
         and event.get("ref") == "refs/heads/main" and event.get("forced") is False
         and event.get("deleted") is False and event.get("repository", {}).get("full_name") == REPO
         and event.get("repository", {}).get("private") is False, "EXACT_MAIN_CUSTODY_SUCCESSOR")
    run_meta = api("/actions/runs/" + run)
    need(run_meta.get("id") == int(run) and run_meta.get("head_sha") == head
         and run_meta.get("run_attempt") == 1 and run_meta.get("event") == "push"
         and run_meta.get("head_branch") == "main" and run_meta.get("path") == WORKFLOW
         and run_meta.get("status") == "in_progress" and run_meta.get("conclusion") is None
         and run_meta.get("repository", {}).get("full_name") == REPO
         and run_meta.get("repository", {}).get("private") is False, "API_ACTUAL_CUSTODY_RUN")
    jobs = api("/actions/runs/" + run + "/attempts/1/jobs")
    need(jobs.get("total_count", MAX_MEMBERS) <= 30, "BOUNDED_CUSTODY_JOB_ROSTER")
    selected = [job for job in jobs.get("jobs", []) if job.get("name") == "custody"]
    need(len(selected) == 1, "UNIQUE_ACTUAL_CUSTODY_JOB")
    job = selected[0]
    need(type(job.get("id")) is int and job["id"] > 0 and job.get("run_id") == int(run)
         and job.get("head_sha") == head and job.get("run_attempt") == 1
         and job.get("status") == "in_progress" and job.get("conclusion") is None, "API_ACTUAL_CUSTODY_JOB")
    commit = api("/commits/" + head)
    need(commit.get("sha") == head and commit.get("parents")
         and commit["parents"][0].get("sha") == plan["next_main_before"], "API_CUSTODY_MAIN_PARENT")
    source_run = dict(repository=REPO, run_id=int(run), commit=head, parent=plan["next_main_before"], attempt=1)
    return source_run, {"workflow_path": WORKFLOW, "job_id": job["id"], "job_name": "custody",
                        "run": run_meta, "job": job, "commit": commit}


def safe_name(value):
    need(isinstance(value, str) and value and "\\" not in value and "\0" not in value,
         "SAFE_CUSTODY_MEMBER")
    path = PurePosixPath(value)
    need(not path.is_absolute() and path.as_posix() == value
         and all(part not in (".", "..", "") for part in path.parts), "SAFE_CUSTODY_MEMBER")
    return value


def extract_inventory(archive, inventory_path, output, pin, inventory_sha):
    need(file_pin(archive) == pin and file_pin(inventory_path, 8 * 1024 ** 2)["sha256"] == inventory_sha,
         "FROZEN_CUSTODY_INPUT_BYTES")
    inventory = read(inventory_path)
    need(set(inventory) == {"schema", "files"} and inventory["schema"] == "kws-v7-custody-input-files-v1"
         and isinstance(inventory["files"], list) and 0 < len(inventory["files"]) <= MAX_MEMBERS,
         "FROZEN_INPUT_INVENTORY")
    entries = {}
    for item in inventory["files"]:
        need(set(item) == {"path", "bytes", "sha256"}, "EXACT_INPUT_MEMBER_PIN")
        name = safe_name(item["path"])
        need(name not in entries and digest(item["sha256"]) and type(item["bytes"]) is int
             and 0 <= item["bytes"] <= MAX_MEMBER, "BOUNDED_UNIQUE_INPUT_MEMBER")
        need(name == "SOURCE_REGISTRATION.json" or name.startswith(("entry/", "evaluations/", "native/", "kit/", "stage/")),
             "ONLY_DECLARED_CUSTODY_INPUT_TREES")
        entries[name] = item
    need(sum(item["bytes"] for item in entries.values()) <= MAX_EXPANDED, "BOUNDED_EXPANDED_INPUT")
    output = Path(output)
    need(not output.exists() and not any(p.is_symlink() for p in (output, *output.parents)), "NEW_INPUT_EXTRACTION")
    with zipfile.ZipFile(archive) as zip_file:
        members = zip_file.infolist()
        need(len(members) <= MAX_MEMBERS and len({m.filename for m in members}) == len(members)
             and all(not m.is_dir() for m in members) and {m.filename for m in members} == set(entries),
             "EXACT_ARCHIVE_MEMBER_ROSTER")
        for member in members:
            mode = member.external_attr >> 16
            need(not member.flag_bits & 1 and stat.S_IFMT(mode) in (0, stat.S_IFREG)
                 and member.file_size == entries[member.filename]["bytes"], "REGULAR_SIZED_ARCHIVE_MEMBER")
        output.mkdir(mode=0o700)
        for member in members:
            raw = zip_file.read(member)
            need(len(raw) == entries[member.filename]["bytes"] and sha(raw) == entries[member.filename]["sha256"],
                 "CUSTODY_MEMBER_BYTE_READBACK:" + member.filename)
            target = output / member.filename
            target.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with target.open("xb") as stream:
                stream.write(raw)
    return inventory


def receive(args):
    plan = validate_plan(read(args.plan))
    need(plan["enabled"], "CUSTODY_DISABLED_INPUT_TRANSPORT_UNBOUND")
    published_code(plan["pipeline_commit"], plan["code_pins"])
    source_run, api_identity = actual_job(plan)
    need(subprocess.check_output(["git", "-C", str(args.repo), "rev-parse", "HEAD"], text=True).strip()
         == source_run["commit"], "ACTUAL_DATA_MAIN_CHECKOUT")
    output = Path(args.output)
    need(not output.exists() and output.parent.is_dir(), "NEW_CUSTODY_OUTPUT")
    output.mkdir(mode=0o700)
    original = output / "private-input"
    inventory = extract_inventory(args.input_archive, args.inventory, original,
                                  plan["ingress"]["archive"], plan["ingress"]["inventory_sha256"])
    need(bridge.sha(original / "SOURCE_REGISTRATION.json") == plan["source_registration_sha256"],
         "ACTUAL_REGISTERED_INPUT_SOURCE")
    source_path = output / "SOURCE_RUN.json"
    trainer.write_once(source_path, source_run)
    trainer.write_once(output / "PRIVATE_API_CUSTODY.json", api_identity)
    # The original verifier selects ffmpeg from the independently prepared
    # replay environment and checks its exact original SHA. Never execute a
    # binary supplied inside the evidence archive.
    builder = SimpleNamespace(entry=original / "entry", source_registration=original / "SOURCE_REGISTRATION.json",
        source_registration_sha256=plan["source_registration_sha256"], source_registration_ref=plan["source_registration_ref"],
        repo=args.repo, evaluations=original / "evaluations", native=original / "native/formal96", kit=original / "kit",
        stage=original / "stage", source_run=source_path, output=output / "private-packet",
        admission=output / "private-admission", snapshots=output / "private-snapshots")
    outcome = packet_builder.build(builder)
    readiness = read(builder.admission / "G3_READINESS.json")
    qualified = sorted(candidate for candidate, value in readiness["candidate_manifests"].items()
                       if value["training_snapshot_allowed"] is True)
    need((outcome == 0) == bool(qualified), "CANDIDATE_RELATIVE_CUSTODY_OUTCOME")
    corpus = read(builder.output / "CORPUS_MANIFEST.json")
    execution = read(builder.output / "EXECUTION_PLAN.json")
    common = dict(schema="kws-v7-real-snapshot-custody-v1", source_run=source_run,
        workflow_path=WORKFLOW, job_id=api_identity["job_id"], job_name="custody",
        input_archive=plan["ingress"]["archive"], input_inventory_sha256=plan["ingress"]["inventory_sha256"],
        source_plan_sha256=plan["source_registration_sha256"], source_bundle=execution["source_bundle"],
        final_ipa=execution["final_ipa"], packet_files_sha256=bridge.sha(builder.output / "FILES.json"),
        runtime_mode=corpus["runtime_mode"], tts_binary_sha256=corpus["tts_binary_sha256"],
        confirmation_receipt_sha256=bridge.sha(builder.admission / "TRAINING_CONFIRMATION.json"),
        qualified_candidates=qualified, both_candidates_ready=readiness["data_admitted"],
        training_executed=False, optimizer_updates=0, product_promotion_allowed=False)
    for candidate in qualified:
        publish = output / "publish" / candidate
        publish.mkdir(parents=True, mode=0o700)
        shutil.copytree(builder.snapshots / candidate, publish / "snapshot")
        shutil.copyfile(builder.admission / "TRAINING_CONFIRMATION.json", publish / "TRAINING_CONFIRMATION.json")
        trainer.write_once(publish / "CUSTODY.json", dict(common, candidate=candidate,
            snapshot_sha256=bridge.sha(publish / "snapshot/SNAPSHOT.json")))
    summary = dict(schema="kws-v7-custody-summary-v1", source_run=source_run, job_id=api_identity["job_id"],
        input_files=len(inventory["files"]), qualified_candidates=qualified,
        both_candidates_ready=readiness["data_admitted"], training_executed=False,
        full_packet_upload_authorized=False, input_transport_implemented_here=False)
    trainer.write_once(output / "SUMMARY.json", summary)
    github_output = os.environ.get("GITHUB_OUTPUT")
    if github_output:
        with Path(github_output).open("a") as stream:
            for candidate in ("MERO", "VOSEN"):
                stream.write(candidate.lower() + "=" + str(candidate in qualified).lower() + "\n")
    print(json.dumps(summary, sort_keys=True))
    return outcome


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, default=PLAN)
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--source-check", action="store_true")
    mode.add_argument("--receive", action="store_true")
    for name in ("input-archive", "inventory", "repo", "output"):
        cli.add_argument("--" + name, type=Path)
    args = cli.parse_args()
    if args.source_check:
        plan = validate_plan(read(args.plan))
        print(json.dumps(dict(enabled=plan["enabled"], ingress=plan["ingress"]["status"],
                              actual_custody_executed=False, training_executed=False)))
        return 0
    need(all(getattr(args, name) is not None for name in ("input_archive", "inventory", "repo", "output")),
         "CUSTODY_RECEIVER_ARGUMENTS")
    return receive(args)


if __name__ == "__main__":
    raise SystemExit(main())
