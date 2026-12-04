"""Durable entered/returned/update records; no numerical execution or resume.

The trusted coordinator owns this directory outside the worker's mounts. Raw
first returns are durable before qualification. A forward's expected shape and
dtype are bound before entry, not supplied by the return. Optimizer.step's None
return is distinct from separately recorded post-update state digests.

Qualification here checks serialization, finite values, geometry and ordering;
it does not prove that a tensor came from a particular model. Actual model hooks,
state serialization and training authorization are deliberately not implemented.
The external persistent claim, not this directory, enforces study-wide once-only
execution. Missing terminal evidence means UNKNOWN and never frees the claim.
"""
from __future__ import annotations

from collections import Counter
import copy
import datetime
import math
import os
from pathlib import Path
import struct
import threading

from .claims import execution_id
from .identity import (BUDGET, CANDIDATES, KIND, PURPOSES, canonical, digest,
                       exact, integer, need, parse, sha, study)

KINDS = ("train_forward", "update", "frozen_reload_forward", "onnx_trace_forward", "development_forward")
CAPS = dict(zip(KINDS, (384, 192, 2, 1, 24)))
UPDATE_CONTRACT = {"semantic": "optimizer-step-none", "original_return": "None",
                   "post_update_state_digests_required": True}


def regular_tree_path(path):
    path = Path(path)
    need(path.is_absolute() and not any(p.is_symlink() for p in (path, *path.parents)), "NO_SYMLINK_STORAGE_PATH")
    return path


def fsync_directory(path):
    fd = os.open(path, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def write_new(path, raw):
    """Keep partial files on failure; never replace, retry or hide an I/O error."""
    path = regular_tree_path(path)
    need(type(raw) is bytes, "EXACT_ORIGINAL_BYTES")
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600)
    try:
        with os.fdopen(fd, "wb", closefd=False) as stream:
            need(stream.write(raw) == len(raw), "COMPLETE_ORIGINAL_WRITE")
            stream.flush()
            os.fsync(fd)
    finally:
        os.close(fd)
    fsync_directory(path.parent)
    return {"file": path.name, "bytes": len(raw), "sha256": sha(raw)}


def _utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def _time(value):
    need(type(value) is str and datetime.datetime.fromisoformat(value).tzinfo is not None, "UTC_EVENT_TIME")


def _roster(value, minimum, maximum):
    need(type(value) is list and minimum <= len(value) <= maximum
         and all(digest(x) for x in value) and len(set(value)) == len(value), "COMPLETE_FIXED_ROW_ROSTER")


def logits_contract(input_features_sha256, frames):
    need(digest(input_features_sha256) and integer(frames, 35), "ACTUAL_REQUEST_FEATURE_GEOMETRY")
    return {"semantic": "v7-ctc-logits", "dtype": "<f4", "shape": [1, frames, 4],
            "input_features_sha256": input_features_sha256, "input_frames": frames}


def _return_contract(kind, value):
    if kind == "update":
        need(type(value) is dict and canonical(value) == canonical(UPDATE_CONTRACT), "STEP_NONE_IS_NOT_MODEL_LOGITS")
        return
    exact(value, ("semantic", "dtype", "shape", "input_features_sha256", "input_frames"), "ENTERED_EXPECTED_LOGITS_CONTRACT")
    need(integer(value["input_frames"], 35)
         and canonical(value) == canonical(logits_contract(value["input_features_sha256"], value["input_frames"])),
         "EXPECTED_BATCH_ONE_TIME_FOUR_FLOAT32_LOGITS")


def _load_raw(root, pin):
    exact(pin, ("file", "bytes", "sha256"), "EXACT_ORIGINAL_RETURN_PIN")
    need(type(pin["file"]) is str and Path(pin["file"]).name == pin["file"]
         and integer(pin["bytes"], 1) and digest(pin["sha256"]), "ORIGINAL_RAW_FILE_PIN")
    path = regular_tree_path(root / pin["file"])
    need(path.is_file(), "ORIGINAL_RETURN_FILE_REQUIRED")
    raw = path.read_bytes()
    need(len(raw) == pin["bytes"] and sha(raw) == pin["sha256"], "FULL_ORIGINAL_RETURN_BYTES")
    return raw


def _qualify(contract, raw, post_update_state_digests):
    if contract["semantic"] == "optimizer-step-none":
        need(raw == b"null\n", "OPTIMIZER_ORIGINAL_RETURN_MUST_BE_NONE")
        exact(post_update_state_digests, ("model_sha256", "optimizer_sha256", "rng_sha256"), "SEPARATE_POST_UPDATE_STATE_EVIDENCE")
        need(all(digest(x) for x in post_update_state_digests.values()), "POST_UPDATE_STATE_DIGESTS")
    else:
        need(post_update_state_digests is None, "FORWARD_RETURN_NOT_OPTIMIZER_STATE")
        need(len(raw) == math.prod(contract["shape"]) * 4, "PREDECLARED_COMPLETE_LOGITS_BYTES")
        need(all(math.isfinite(x[0]) for x in struct.iter_unpack("<f", raw)), "NONFINITE_ORIGINAL_RETURN_RETAINED")


class _State:
    """One strict state machine used both before writes and in read-only replay."""

    def __init__(self, started):
        exact(started, ("schema", "kind", "purpose", "study_id", "candidate", "execution_id", "attempt",
              "plan_file_sha256", "claim_receipt_sha256", "budget", "expected_training_rows",
              "expected_development_rows", "time", "training_authority"), "EXACT_LEDGER_START")
        need(started["schema"] == "kws-v7-local-ledger-started-v1" and started["kind"] == KIND
             and started["purpose"] in PURPOSES and started["candidate"] in CANDIDATES
             and type(started["attempt"]) is int and started["attempt"] == 1
             and digest(started["plan_file_sha256"]) and digest(started["claim_receipt_sha256"])
             and canonical(started["budget"]) == canonical(BUDGET) and started["training_authority"] is False,
             "STRICT_TYPED_LEDGER_SCOPE_AND_FIXED_BUDGET")
        study(started["study_id"]); execution_id(started["execution_id"]); _time(started["time"])
        _roster(started["expected_training_rows"], 36, 96)
        _roster(started["expected_development_rows"], 12, 24)
        need(set(started["expected_training_rows"]).isdisjoint(started["expected_development_rows"]), "TRAIN_DEV_DISJOINT")
        self.train = set(started["expected_training_rows"])
        self.dev = set(started["expected_development_rows"])
        self.dev_entered, self.dev_qualified = set(), set()
        self.counts = {key: Counter(dict.fromkeys(KINDS, 0)) for key in ("entered", "returned", "qualified")}
        self.pending = None
        self.frozen = False
        self.raw_files = set()

    def enter(self, payload, event_sha256, sequence):
        exact(payload, ("kind", "ordinal", "request_sha256", "row_sha256", "return_contract"), "EXACT_ENTERED_CALL")
        kind = payload["kind"]
        need(kind in KINDS and digest(payload["request_sha256"]) and self.pending is None, "ONE_REGISTERED_PENDING_CALL")
        need(type(payload["ordinal"]) is int and payload["ordinal"] == self.counts["entered"][kind] + 1
             and payload["ordinal"] <= CAPS[kind], "EXACT_ORDINAL_AND_ATTEMPT_CAP")
        _return_contract(kind, payload["return_contract"])
        q = self.counts["qualified"]
        if kind == "train_forward":
            need(not self.frozen and payload["row_sha256"] in self.train
                 and q[kind] - 2 * q["update"] < 2, "TWO_REGISTERED_TRAIN_RETURNS_PER_UPDATE")
        elif kind == "update":
            need(not self.frozen and payload["row_sha256"] is None
                 and q["train_forward"] == 2 * (q["update"] + 1), "UPDATE_AFTER_TWO_TRAIN_RETURNS_ONLY")
        else:
            need(self.frozen, "FROZEN_BEFORE_AUXILIARY_OR_DEV")
            if kind == "development_forward":
                need(payload["row_sha256"] in self.dev and payload["row_sha256"] not in self.dev_entered,
                     "FULL_REGISTERED_DEV_ONCE_NO_OTHER_ROWS")
                self.dev_entered.add(payload["row_sha256"])
            else:
                need(payload["row_sha256"] is None, "AUXILIARY_NOT_A_DATA_ROW")
        self.counts["entered"][kind] += 1
        self.pending = dict(payload, entered_sha256=event_sha256, entered_sequence=sequence)

    def apply(self, event, event_sha256, root):
        name, payload = event["event"], event["payload"]
        if name == "entered":
            self.enter(payload, event_sha256, event["sequence"])
            return
        if name == "frozen":
            exact(payload, ("model_sha256", "train_only_normalization_sha256"), "FROZEN_STATE_PINS")
            need(not self.frozen and self.pending is None and all(digest(v) for v in payload.values())
                 and self.counts["qualified"]["train_forward"] == 384 and self.counts["qualified"]["update"] == 192,
                 "FREEZE_EXACTLY_ONCE_AFTER_FULL_TRAINING")
            self.frozen = True
            return
        need(name in ("returned", "qualified") and self.pending is not None, "EXACT_EVENT_ENUM_AND_PENDING_CALL")
        call = self.pending
        need(type(payload) is dict and payload.get("kind") == call["kind"]
             and type(payload.get("ordinal")) is int and payload["ordinal"] == call["ordinal"], "RETURN_KIND_AND_ORDINAL_BINDING")
        if name == "returned":
            exact(payload, ("entered_sha256", "kind", "ordinal", "original_return", "post_update_state_digests"), "EXACT_FIRST_RETURN")
            need("returned_sha256" not in call and payload["entered_sha256"] == call["entered_sha256"], "ONE_RETURN_FOR_EXACT_ENTERED_EVENT")
            pin = payload["original_return"]
            need(type(pin) is dict and pin.get("file") == f"return-{call['entered_sequence']:06d}.bin",
                 "RAW_RETURN_BOUND_TO_THIS_CALL")
            _load_raw(root, pin)
            self.raw_files.add(pin["file"])
            self.counts["returned"][call["kind"]] += 1
            self.pending.update(returned_sha256=event_sha256, original_return=pin,
                                post_update_state_digests=payload["post_update_state_digests"])
        else:
            exact(payload, ("returned_sha256", "kind", "ordinal"), "EXACT_QUALIFICATION")
            need("returned_sha256" in call and payload["returned_sha256"] == call["returned_sha256"], "EXACT_DURABLE_RETURN_BEFORE_QUALIFICATION")
            _qualify(call["return_contract"], _load_raw(root, call["original_return"]), call["post_update_state_digests"])
            self.counts["qualified"][call["kind"]] += 1
            if call["kind"] == "development_forward":
                self.dev_qualified.add(call["row_sha256"])
            self.pending = None

    def summary(self):
        return {**{k: dict(v) for k, v in self.counts.items()}, "development_expected": len(self.dev),
                "development_qualified": len(self.dev_qualified)}

    def complete(self):
        q = self.counts["qualified"]
        need(self.pending is None and self.frozen and q["train_forward"] == 384 and q["update"] == 192
             and q["frozen_reload_forward"] == 2 and q["onnx_trace_forward"] == 1
             and self.dev_qualified == self.dev and self.counts["entered"] == self.counts["returned"] == q,
             "ALL_FIXED_TRAIN_AUX_AND_FULL_DEV_FIRST_RETURNS")

    def stop_status(self):
        return "UNKNOWN" if self.pending is not None and "returned_sha256" not in self.pending else "STOPPED"


def _event_contract(value, sequence, previous):
    exact(value, ("schema", "sequence", "event", "previous_sha256", "time", "payload"), "EXACT_EVENT_ENVELOPE")
    need(value["schema"] == "kws-v7-local-ledger-event-v1" and type(value["sequence"]) is int
         and value["sequence"] == sequence and value["previous_sha256"] == previous, "CONTIGUOUS_IMMUTABLE_EVENT_CHAIN")
    _time(value["time"])


class FirstReturnLedger:
    @classmethod
    def create(cls, directory, *, purpose, study_id, candidate, execution_id_value,
               plan_file_sha256, claim_receipt_sha256, expected_training_rows, expected_development_rows):
        started = {"schema": "kws-v7-local-ledger-started-v1", "kind": KIND, "purpose": purpose,
                   "study_id": study_id, "candidate": candidate, "execution_id": execution_id_value,
                   "attempt": 1, "plan_file_sha256": plan_file_sha256, "claim_receipt_sha256": claim_receipt_sha256,
                   "budget": BUDGET, "expected_training_rows": expected_training_rows,
                   "expected_development_rows": expected_development_rows, "time": _utc(), "training_authority": False}
        state = _State(started)
        root = regular_tree_path(directory)
        need(root.parent.is_dir(), "EXISTING_TRUSTED_LEDGER_PARENT")
        root.mkdir(mode=0o700, exist_ok=False); fsync_directory(root.parent)
        self = object.__new__(cls)
        self.root, self.state = root, state
        self.owner_pid, self.lock = os.getpid(), threading.RLock()
        self.broken = self.terminal = False
        self.sequence = 0
        self.started = write_new(root / "STARTED.json", canonical(started) + b"\n")
        self.previous_sha256 = self.started["sha256"]
        return self

    def __init__(self, *_args, **_kwargs):
        raise ValueError("USE_CREATE_NO_REOPEN_OR_RESUME")

    def _live(self):
        need(os.getpid() == self.owner_pid and not self.broken and not self.terminal, "CLOSED_UNKNOWN_OR_FORKED_LEDGER_NO_RESUME")

    def _event(self, name, payload):
        self._live()
        value = {"schema": "kws-v7-local-ledger-event-v1", "sequence": self.sequence + 1,
                 "event": name, "previous_sha256": self.previous_sha256, "time": _utc(), "payload": payload}
        raw = canonical(value) + b"\n"
        trial = copy.deepcopy(self.state)
        trial.apply(value, sha(raw), self.root)
        try:
            pin = write_new(self.root / f"{self.sequence + 1:06d}.{name}.json", raw)
        except BaseException:
            self.broken = True
            raise
        self.state = trial
        self.sequence += 1
        self.previous_sha256 = pin["sha256"]
        return pin

    def entered(self, kind, *, request_sha256, return_contract, row_sha256=None):
        with self.lock:
            self._live()
            need(kind in KINDS, "REGISTERED_CALL_KIND")
            call = {"kind": kind, "ordinal": self.state.counts["entered"][kind] + 1,
                    "request_sha256": request_sha256, "row_sha256": row_sha256,
                    "return_contract": copy.deepcopy(return_contract)}
            return self._event("entered", call)

    def returned(self, raw, *, post_update_state_digests=None):
        with self.lock:
            self._live()
            need(self.state.pending is not None and "returned_sha256" not in self.state.pending,
                 "ONE_FIRST_RETURN_FOR_ENTERED_CALL")
            call = dict(self.state.pending)
            try:
                pin = write_new(self.root / f"return-{call['entered_sequence']:06d}.bin", raw)
                returned = self._event("returned", {"entered_sha256": call["entered_sha256"],
                    "kind": call["kind"], "ordinal": call["ordinal"], "original_return": pin,
                    "post_update_state_digests": post_update_state_digests})
                return self._event("qualified", {"returned_sha256": returned["sha256"],
                    "kind": call["kind"], "ordinal": call["ordinal"]})
            except BaseException as error:
                if not self.broken:
                    self.stop("RETURN_NOT_QUALIFIED", error_type=type(error).__name__)
                raise

    def freeze(self, *, model_sha256, normalization_sha256):
        with self.lock:
            return self._event("frozen", {"model_sha256": model_sha256,
                                          "train_only_normalization_sha256": normalization_sha256})

    def _terminal(self, status, reason=None, error_type=None):
        receipt = {"schema": "kws-v7-local-ledger-terminal-v1", "status": status,
                   "reason": reason, "error_type": error_type, "counts": self.state.summary(),
                   "pending": self.state.pending, "last_event_sha256": self.previous_sha256,
                   "resume_allowed": False, "release_claim_allowed": False, "training_authority": False}
        try:
            return write_new(self.root / ("COMPLETED.json" if status == "COMPLETED" else "STOP.json"), canonical(receipt) + b"\n")
        finally:
            self.terminal = True

    def stop(self, reason, *, error_type=None):
        with self.lock:
            self._live()
            need(type(reason) is str and reason and len(reason) <= 160
                 and (error_type is None or type(error_type) is str), "BOUNDED_STOP_REASON")
            return self._terminal(self.state.stop_status(), reason, error_type)

    def complete(self):
        with self.lock:
            self._live(); self.state.complete()
            return self._terminal("COMPLETED")


def inspect_ledger(directory):
    """Replay the full state machine and requalify original tensors; never resume."""
    root = regular_tree_path(directory)
    started_raw = regular_tree_path(root / "STARTED.json").read_bytes()
    state = _State(parse(started_raw))
    previous = sha(started_raw)
    events = sorted(root.glob("[0-9][0-9][0-9][0-9][0-9][0-9].*.json"))
    expected_files = {"STARTED.json"}
    for sequence, path in enumerate(events, 1):
        raw = regular_tree_path(path).read_bytes(); value = parse(raw)
        _event_contract(value, sequence, previous)
        need(path.name == f"{sequence:06d}.{value['event']}.json", "EVENT_FILENAME_BINDS_SEQUENCE_AND_TYPE")
        state.apply(value, sha(raw), root)
        previous = sha(raw); expected_files.add(path.name)
    expected_files.update(state.raw_files)
    terminals = [p for p in (root / "STOP.json", root / "COMPLETED.json") if p.exists()]
    need(len(terminals) <= 1, "ONE_TERMINAL_RECEIPT")
    status = "UNKNOWN"
    if terminals:
        terminal = parse(regular_tree_path(terminals[0]).read_bytes())
        exact(terminal, ("schema", "status", "reason", "error_type", "counts", "pending", "last_event_sha256",
                         "resume_allowed", "release_claim_allowed", "training_authority"), "EXACT_TERMINAL_RECEIPT")
        need(terminal["schema"] == "kws-v7-local-ledger-terminal-v1" and terminal["last_event_sha256"] == previous
             and terminal["resume_allowed"] is False and terminal["release_claim_allowed"] is False
             and terminal["training_authority"] is False and canonical(terminal["counts"]) == canonical(state.summary())
             and canonical(terminal["pending"]) == canonical(state.pending), "TERMINAL_BOUND_TO_ACTUAL_STATE")
        status = terminal["status"]
        if status == "COMPLETED":
            need(terminals[0].name == "COMPLETED.json" and terminal["reason"] is None and terminal["error_type"] is None,
                 "EXACT_COMPLETED_ENVELOPE")
            state.complete()
        else:
            need(terminals[0].name == "STOP.json" and status == state.stop_status()
                 and type(terminal["reason"]) is str and bool(terminal["reason"]), "EXACT_STOP_OR_UNKNOWN_STATE")
        expected_files.add(terminals[0].name)
    # Interrupted writes may leave an uncommitted/partial raw file. Preserve it
    # and report UNKNOWN; it can never coexist with a qualifying COMPLETED.
    extras = {p.name for p in root.iterdir()} - expected_files
    if extras:
        need(status != "COMPLETED", "UNDECLARED_FILES_PREVENT_COMPLETION")
        status = "UNKNOWN"
    return {"status": status, "events": len(events), "counts": state.summary(),
            "uncommitted_files": sorted(extras), "last_event_sha256": previous,
            "resume_allowed": False, "training_authority": False}
