"""Authenticate real candidate snapshot artifacts and run the unchanged one-shot trainer.

The binding command creates reviewable copies only after real completed custody
artifacts exist. The training command downloads only its candidate's snapshot,
never the full source packet or raw observers, and never recomputes admission.
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import re
import shutil
import stat
import subprocess
import sys
import urllib.error
import urllib.parse
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "automation"))
import english_kws_v7_custody as custody
trainer = custody.trainer
ipa = trainer.ipa
need, read, sha = trainer.need, trainer.read_json, trainer.sha
WORKFLOW = ".github/workflows/english-kws-v7-train.yml"
BINDING = ROOT / "configs/research/english-kws-v7-training-artifacts.json"
CODE_FILES = (*custody.CODE_FILES, "automation/english_kws_v7_training_handoff.py",
              "training/setup_core_runtime.sh", "tools/research_runtime.py",
              "configs/runtime/research-runtime.json", "training/requirements.lock")
MAX_SNAPSHOT_ZIP = 64 * 1024 ** 2
MAX_SNAPSHOT_MEMBER = 4 * 1024 ** 2


def validate_binding(binding, plan_raw, plan):
    need(set(binding) == {"schema", "enabled", "pipeline_commit", "code_pins", "training_plan_sha256", "artifacts"}
         and binding["schema"] == "kws-v7-real-training-artifacts-v1"
         and type(binding["enabled"]) is bool and binding["enabled"] == plan["enabled"],
         "EXACT_TRAINING_ARTIFACT_BINDING")
    if not binding["enabled"]:
        need(binding["pipeline_commit"] is None and binding["training_plan_sha256"] is None
             and binding["code_pins"] == {} and binding["artifacts"] == {}, "EXACT_DISABLED_ARTIFACT_BINDING")
        return binding
    need(re.fullmatch("[a-f0-9]{40}", str(binding["pipeline_commit"]))
         and binding["training_plan_sha256"] == sha(plan_raw)
         and set(binding["code_pins"]) == set(CODE_FILES)
         and all(trainer.is_digest(pin) for pin in binding["code_pins"].values())
         and set(binding["artifacts"]) == set(plan["research_release"]["snapshots"]),
         "EXACT_RELEASE_CANDIDATE_ARTIFACT_ROSTER")
    for candidate, pin in binding["artifacts"].items():
        need(set(pin) == {"id", "name", "bytes", "sha256", "run_id", "job_id", "head_sha", "custody_sha256"}
             and all(type(pin[k]) is int and pin[k] > 0 for k in ("id", "run_id", "job_id", "bytes"))
             and pin["bytes"] <= MAX_SNAPSHOT_ZIP
             and pin["name"] == "v7-train-dev-" + candidate.lower() + "-" + str(pin["run_id"])
             and pin["head_sha"] == plan["source_bundle"]["source_run"]["commit"]
             and pin["run_id"] == plan["source_bundle"]["source_run"]["run_id"]
             and all(trainer.is_digest(pin[k]) for k in ("sha256", "custody_sha256")),
             "REAL_CANDIDATE_ARTIFACT_PIN")
    need(len({p["id"] for p in binding["artifacts"].values()}) == len(binding["artifacts"]),
         "DISTINCT_CANDIDATE_ARTIFACTS")
    return binding


def artifact_metadata(artifact_id, *, api=custody.api_get):
    need(type(artifact_id) is int and artifact_id > 0, "REAL_POSITIVE_ARTIFACT_ID")
    meta = api("/actions/artifacts/" + str(artifact_id))
    need(meta.get("id") == artifact_id and meta.get("expired") is False
         and type(meta.get("size_in_bytes")) is int and 0 < meta["size_in_bytes"] <= MAX_SNAPSHOT_ZIP
         and re.fullmatch("sha256:[a-f0-9]{64}", str(meta.get("digest")))
         and type(meta.get("workflow_run", {}).get("id")) is int,
         "ACTUAL_UNEXPIRED_ARTIFACT_METADATA")
    return meta


def download_artifact(artifact_id, output, expected):
    """Drop Authorization at the official artifact API's signed redirect."""
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, req, fp, code, msg, headers, newurl):
            return None
    token = os.environ.get("GH_TOKEN")
    need(token, "JOB_READ_TOKEN_REQUIRED")
    request = urllib.request.Request("https://api.github.com/repos/" + custody.REPO +
        "/actions/artifacts/" + str(artifact_id) + "/zip",
        headers={"Authorization": "Bearer " + token, "Accept": "application/vnd.github+json",
                 "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "kws-v7-training-handoff"})
    try:
        urllib.request.build_opener(NoRedirect).open(request, timeout=45)
    except urllib.error.HTTPError as response:
        need(response.code == 302, "OFFICIAL_ARTIFACT_DOWNLOAD_REDIRECT")
        location = response.headers.get("Location", "")
    else:
        raise ValueError("OFFICIAL_ARTIFACT_DOWNLOAD_REDIRECT")
    parsed = urllib.parse.urlparse(location)
    need(parsed.scheme == "https" and parsed.hostname and parsed.username is None and parsed.password is None,
         "HTTPS_ARTIFACT_RESULT_LOCATION")
    output = Path(output)
    need(not output.exists(), "NEW_ARTIFACT_ZIP")
    # The second request intentionally has no GitHub token/header.
    with urllib.request.urlopen(urllib.request.Request(location), timeout=45) as stream, output.open("xb") as target:
        written = 0
        for block in iter(lambda: stream.read(1024 ** 2), b""):
            written += len(block)
            need(written <= expected["bytes"] <= MAX_SNAPSHOT_ZIP, "BOUNDED_ARTIFACT_DOWNLOAD")
            target.write(block)
    need(custody.file_pin(output, MAX_SNAPSHOT_ZIP) == expected, "EXACT_ARTIFACT_ZIP_BYTES")


def read_snapshot_custody(archive):
    """Open only the small custody record before authenticating its source job."""
    with zipfile.ZipFile(archive) as source:
        matches = [member for member in source.infolist() if member.filename == "CUSTODY.json"]
        need(len(matches) == 1, "UNIQUE_SNAPSHOT_CUSTODY_RECORD")
        member = matches[0]
        need(not member.is_dir() and not member.flag_bits & 1
             and stat.S_IFMT(member.external_attr >> 16) in (0, stat.S_IFREG)
             and 0 < member.file_size <= MAX_SNAPSHOT_MEMBER, "REGULAR_BOUNDED_CUSTODY_RECORD")
        raw = source.read(member)
    record = json.loads(raw, object_pairs_hook=trainer.unique_pairs)
    need(isinstance(record, dict), "SNAPSHOT_CUSTODY_OBJECT")
    return record, sha(raw)


def extract_snapshot(archive, output, candidate):
    """Reject unlisted/full-packet/reserved-role members before extracting PCM."""
    need(candidate in ipa.TARGETS, "EXACT_CANDIDATE")
    output = Path(output)
    need(not output.exists() and not any(p.is_symlink() for p in (output, *output.parents)),
         "NEW_CANDIDATE_EXTRACTION")
    with zipfile.ZipFile(archive) as source:
        members = source.infolist()
        names = [custody.safe_name(member.filename) for member in members]
        need(0 < len(names) <= 220 and len(set(names)) == len(names)
             and all(not member.is_dir() and not member.flag_bits & 1
                     and stat.S_IFMT(member.external_attr >> 16) in (0, stat.S_IFREG)
                     and member.file_size <= MAX_SNAPSHOT_MEMBER for member in members),
             "REGULAR_BOUNDED_SNAPSHOT_ARCHIVE")
        metadata_names = {"CUSTODY.json", "TRAINING_CONFIRMATION.json", "snapshot/MANIFEST.json",
                          "snapshot/FILES.json", "snapshot/SNAPSHOT.json"}
        need(metadata_names <= set(names), "CANDIDATE_SNAPSHOT_METADATA")
        manifest = json.loads(source.read("snapshot/MANIFEST.json"), object_pairs_hook=trainer.unique_pairs)
        inventory = json.loads(source.read("snapshot/FILES.json"), object_pairs_hook=trainer.unique_pairs)
        need(manifest.get("candidate") == candidate and manifest.get("rows")
             and all(row.get("role") in ("train", "development") for row in manifest["rows"])
             and all(group.get("role") in ("train", "development") for group in manifest.get("source_groups", [])),
             "TRAINING_NEVER_RECEIVES_RESERVED_ROLE_PCM")
        required = {"MANIFEST.json"}
        for row in manifest["rows"]:
            for key, extension in (("pcm_path", ".pcm"), ("wav_path", ".wav")):
                name = custody.safe_name(row[key])
                need(name.startswith("audio/") and name.count("/") == 1 and name.endswith(extension),
                     "ONLY_CANDIDATE_AUDIO_MEMBERS")
                required.add(name)
        items = inventory.get("files", [])
        need(len({item["path"] for item in items}) == len(items)
             and {item["path"] for item in items} == required
             and set(names) == metadata_names | {"snapshot/" + name for name in required},
             "NO_FULL_PACKET_OR_EXTRA_ARTIFACT_MEMBERS")
        for item in items:
            need(set(item) == {"path", "bytes", "sha256"} and type(item["bytes"]) is int
                 and 0 <= item["bytes"] <= MAX_SNAPSHOT_MEMBER and trainer.is_digest(item["sha256"]),
                 "SIZED_SNAPSHOT_MEMBER")
            raw = source.read("snapshot/" + item["path"])
            need(len(raw) == item["bytes"] and sha(raw) == item["sha256"], "SNAPSHOT_ARCHIVE_READBACK")
        output.mkdir(mode=0o700)
        for name in names:
            path = output / name
            path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
            with path.open("xb") as target:
                target.write(source.read(name))
    return read(output / "CUSTODY.json")


def source_identity(meta, record, candidate, *, api=custody.api_get):
    run = record.get("source_run", {})
    need(record.get("schema") == "kws-v7-real-snapshot-custody-v1" and record.get("candidate") == candidate
         and set(run) == {"repository", "run_id", "commit", "parent", "attempt"}
         and run.get("repository") == custody.REPO and type(run.get("run_id")) is int and run["run_id"] > 0
         and run.get("attempt") == 1 and all(re.fullmatch("[a-f0-9]{40}", str(run.get(k))) for k in ("commit", "parent"))
         and record.get("workflow_path") == custody.WORKFLOW and record.get("job_name") == "custody"
         and type(record.get("job_id")) is int and record["job_id"] > 0
         and record.get("training_executed") is False and record.get("optimizer_updates") == 0
         and record.get("product_promotion_allowed") is False,
         "ACTUAL_CUSTODY_RECEIPT_IDENTITY")
    need(meta["name"] == "v7-train-dev-" + candidate.lower() + "-" + str(run["run_id"])
         and meta["workflow_run"]["id"] == run["run_id"] and meta["workflow_run"].get("head_sha") == run["commit"],
         "CANDIDATE_ARTIFACT_BELONGS_TO_CUSTODY_RUN")
    run_meta = api("/actions/runs/" + str(run["run_id"]))
    need(run_meta.get("id") == run["run_id"] and run_meta.get("head_sha") == run["commit"]
         and run_meta.get("run_attempt") == 1 and run_meta.get("head_branch") == "main"
         and run_meta.get("event") == "push" and run_meta.get("path") == custody.WORKFLOW
         and run_meta.get("repository", {}).get("full_name") == custody.REPO
         and run_meta.get("repository", {}).get("private") is False and run_meta.get("status") == "completed"
         and run_meta.get("conclusion") in ("success", "failure"), "COMPLETED_ACTUAL_CUSTODY_RUN")
    job = api("/actions/jobs/" + str(record["job_id"]))
    need(job.get("id") == record["job_id"] and job.get("name") == "custody" and job.get("run_id") == run["run_id"]
         and job.get("run_attempt") == 1 and job.get("head_sha") == run["commit"]
         and job.get("status") == "completed" and job.get("conclusion") == "success",
         "SUCCESSFUL_ACTUAL_CUSTODY_JOB")
    commit = api("/commits/" + run["commit"])
    need(commit.get("sha") == run["commit"] and commit.get("parents")
         and commit["parents"][0].get("sha") == run["parent"], "ACTUAL_CUSTODY_PARENT")
    return dict(id=meta["id"], name=meta["name"], bytes=meta["size_in_bytes"], sha256=meta["digest"][7:],
                run_id=run["run_id"], job_id=record["job_id"], head_sha=run["commit"])


def release_from_records(base, records, next_main_before):
    """Build only the actually admitted, nonempty candidate roster."""
    need(records and set(records) <= ipa.TARGETS and re.fullmatch("[a-f0-9]{40}", next_main_before),
         "NONEMPTY_ACTUAL_SNAPSHOT_RELEASE")
    first = next(iter(records.values()))
    same = ("source_run", "source_plan_sha256", "source_bundle", "final_ipa", "packet_files_sha256",
            "runtime_mode", "tts_binary_sha256", "confirmation_receipt_sha256", "qualified_candidates")
    need(all(all(record[k] == first[k] for k in same) for record in records.values())
         and isinstance(first["qualified_candidates"], list)
         and set(records) <= set(first["qualified_candidates"]) <= ipa.TARGETS,
         "ONE_CUSTODY_QUALIFIED_CANDIDATE_ROSTER")
    plan = copy.deepcopy(base)
    need(plan["enabled"] is False, "BIND_ONLY_DISABLED_TRAINER")
    plan.update(enabled=True, status="READY_FOR_MULTISOURCE_G3", next_main_before=next_main_before,
                source_plan_sha256=first["source_plan_sha256"], source_bundle=first["source_bundle"],
                research_release={key:first[key] for key in ("final_ipa", "packet_files_sha256", "runtime_mode",
                                                            "tts_binary_sha256", "confirmation_receipt_sha256")})
    plan["research_release"]["snapshots"] = {candidate:record["snapshot_sha256"] for candidate, record in records.items()}
    plan["execution"]["enabled"] = True
    return trainer.validate_training_plan(plan)


def bind(args):
    """Read real artifacts and write reviewable plan/binding copies; do not publish."""
    base = trainer.load_plan(args.plan)
    output = Path(args.output)
    need(not output.exists() and output.parent.is_dir(), "NEW_TRAINING_BINDING_OUTPUT")
    output.mkdir(mode=0o700)
    saved_api = read(args.api_metadata) if args.api_metadata else None
    if saved_api is not None:
        need(set(saved_api) == {"schema", "repository", "responses"}
             and saved_api["schema"] == "kws-v7-github-api-readback-v1"
             and saved_api["repository"] == custody.REPO and isinstance(saved_api["responses"], dict),
             "SAVED_OFFICIAL_GITHUB_API_READBACK")
        api = saved_api["responses"].__getitem__
    else:
        api = custody.api_get
    archives = {}
    for value in args.artifact_zip:
        candidate, separator, path = value.partition(":")
        need(separator and candidate in ipa.TARGETS and candidate not in archives, "ONE_SAVED_ZIP_PER_CANDIDATE")
        archives[candidate] = Path(path)
    need((saved_api is not None) == bool(archives), "SAVED_API_AND_ARTIFACT_ZIPS_TOGETHER")
    records, pins = {}, {}
    for token in args.candidate_artifact:
        candidate, _, number = token.partition(":")
        need(candidate in ipa.TARGETS and candidate not in records and re.fullmatch("[1-9][0-9]*", number),
             "ONE_REAL_ARTIFACT_PER_CANDIDATE")
        meta = artifact_metadata(int(number), api=api)
        archive = output / (candidate + ".zip")
        zip_pin = {"sha256":meta["digest"][7:], "bytes":meta["size_in_bytes"]}
        if saved_api is not None:
            need(candidate in archives and custody.file_pin(archives[candidate], MAX_SNAPSHOT_ZIP) == zip_pin,
                 "SAVED_EXACT_GITHUB_ARTIFACT_ZIP")
            shutil.copyfile(archives[candidate], archive)
        else:
            download_artifact(int(number), archive, zip_pin)
        record, custody_sha = read_snapshot_custody(archive)
        pins[candidate] = source_identity(meta, record, candidate, api=api) | {"custody_sha256":custody_sha}
        folder = output / candidate
        need(extract_snapshot(archive, folder, candidate) == record
             and custody.file_pin(folder / "CUSTODY.json")["sha256"] == custody_sha,
             "AUTHENTICATED_CUSTODY_RECORD_UNCHANGED")
        records[candidate] = record
    need(not archives or set(archives) == set(records), "ONLY_REQUESTED_CANDIDATE_ZIPS")
    main = api("/branches/main")
    before = main.get("commit", {}).get("sha")
    need(main.get("name") == "main" and re.fullmatch("[a-f0-9]{40}", str(before)), "ACTUAL_TRAINING_MAIN_PREDECESSOR")
    plan = release_from_records(base, records, before)
    for candidate, record in records.items():
        folder = output / candidate
        trainer.verify_confirmation(folder / "TRAINING_CONFIRMATION.json", plan["research_release"])
        trainer.verify_training_snapshot(folder / "snapshot", candidate, plan)
    pipeline = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
    code_pins = {name:custody.file_pin(ROOT / name)["sha256"] for name in CODE_FILES}
    custody.published_code(pipeline, code_pins)
    plan_path = output / "TRAINING_PLAN.json"
    trainer.write_once(plan_path, plan)
    binding = dict(schema="kws-v7-real-training-artifacts-v1", enabled=True, pipeline_commit=pipeline,
        code_pins=code_pins,
        training_plan_sha256=sha(plan_path.read_bytes()), artifacts=pins)
    validate_binding(binding, plan_path.read_bytes(), plan)
    trainer.write_once(output / "TRAINING_ARTIFACTS.json", binding)
    trainer.write_once(output / "BINDING_RECEIPT.json", dict(schema="kws-v7-training-binding-receipt-v1",
        candidates=sorted(records), next_main_before=before, actual_artifact_ids={k:v["id"] for k,v in pins.items()},
        training_executed=False, optimizer_updates=0, remote_writes=0, model_calls=0))
    return 0


def train(args):
    raw = Path(args.plan).read_bytes()
    plan = trainer.load_plan(args.plan)
    binding = validate_binding(read(args.binding), raw, plan)
    identity = trainer.guard(plan)  # Before downloads, PCM, ML imports or any optimizer.
    candidate = args.candidate
    need(candidate in plan["research_release"]["snapshots"], "CANDIDATE_NOT_ADMITTED_FOR_THIS_RELEASE")
    need(os.environ.get("GITHUB_WORKFLOW_REF") == custody.REPO + "/" + WORKFLOW + "@refs/heads/main",
         "EXACT_FIRST_MAIN_TRAINING_WORKFLOW")
    custody.published_code(binding["pipeline_commit"], binding["code_pins"])
    pin = binding["artifacts"][candidate]
    meta = artifact_metadata(pin["id"])
    need({"id":meta["id"], "name":meta["name"], "bytes":meta["size_in_bytes"], "sha256":meta["digest"][7:]}
         == {key:pin[key] for key in ("id", "name", "bytes", "sha256")}, "REGISTERED_ARTIFACT_METADATA")
    work = Path(args.work)
    need(not work.exists() and work.parent.is_dir(), "NEW_TRAINING_ARTIFACT_WORKSPACE")
    work.mkdir(mode=0o700)
    archive = work / "candidate.zip"
    download_artifact(pin["id"], archive, {key:pin[key] for key in ("bytes", "sha256")})
    record, custody_sha = read_snapshot_custody(archive)
    actual = source_identity(meta, record, candidate) | {"custody_sha256":custody_sha}
    need(actual == pin and record["source_run"] == plan["source_bundle"]["source_run"]
         and record["snapshot_sha256"] == plan["research_release"]["snapshots"][candidate],
         "ACTUAL_REGISTERED_CANDIDATE_CUSTODY")
    folder = work / "candidate"
    need(extract_snapshot(archive, folder, candidate) == record
         and custody.file_pin(folder / "CUSTODY.json")["sha256"] == custody_sha,
         "AUTHENTICATED_CUSTODY_RECORD_UNCHANGED")
    trainer.write_once(work / "ARTIFACT_READBACK.json", dict(candidate=candidate, source_artifact=pin,
        training_run=identity, full_source_packet_downloaded=False, full_admission_recomputed=False))
    trainer.run(folder / "snapshot", candidate, args.output, confirmation=folder / "TRAINING_CONFIRMATION.json",
                plan_path=args.plan)
    return 0


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--plan", type=Path, default=trainer.PLAN_PATH)
    cli.add_argument("--binding", type=Path, default=BINDING)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument("--source-check", action="store_true")
    modes.add_argument("--guard", action="store_true")
    modes.add_argument("--bind", action="store_true")
    modes.add_argument("--train", action="store_true")
    cli.add_argument("--candidate-artifact", action="append", default=[])
    cli.add_argument("--api-metadata", type=Path, help="saved actual connected-GitHub API responses for offline binding")
    cli.add_argument("--artifact-zip", action="append", default=[], help="CANDIDATE:/absolute/path to its exact downloaded artifact ZIP")
    cli.add_argument("--candidate", choices=sorted(ipa.TARGETS))
    for name in ("work", "output"):
        cli.add_argument("--" + name, type=Path)
    args = cli.parse_args()
    if args.source_check or args.guard:
        plan = trainer.load_plan(args.plan)
        binding = validate_binding(read(args.binding), Path(args.plan).read_bytes(), plan)
        if args.guard:
            trainer.guard(plan)
        print(json.dumps(dict(enabled=binding["enabled"], qualified_candidates=sorted(binding["artifacts"]),
                              training_executed=False, actual_artifacts_bound=bool(binding["artifacts"]))))
        return 0
    if args.bind:
        need(args.output and args.candidate_artifact, "ACTUAL_ARTIFACTS_AND_NEW_BINDING_OUTPUT_REQUIRED")
        return bind(args)
    need(args.candidate and args.work and args.output, "CANDIDATE_WORK_OUTPUT_REQUIRED")
    return train(args)


if __name__ == "__main__":
    raise SystemExit(main())
