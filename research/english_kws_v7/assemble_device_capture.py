"""Join portable V7 acquisition originals into the existing device-reader schema.

This program executes no model and cannot authenticate a physical collector.
The declared origin stays visible and shipping approval is always false.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import wave

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import score_device_callbacks as device

BLOCK_SCOPE = "v7-pcm-runtime-callback-v1"


def need(test, message):
    if not test:
        raise ValueError(message)


def unique(pairs):
    out = {}
    for key, value in pairs:
        need(key not in out, "duplicate JSON member")
        out[key] = value
    return out


def parse(raw):
    return json.loads(raw, object_pairs_hook=unique,
                      parse_constant=lambda _: need(False, "nonfinite JSON"))


def integer(value, label, minimum=0):
    need(type(value) is int and value >= minimum, "invalid " + label)
    return value


def identifier(value):
    need(isinstance(value, str) and re.fullmatch(r"[A-Za-z0-9_.:-]{1,96}", value),
         "portable capture identifier")
    return value


def digest_file(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_pinned(path, expected):
    device.require_sha256(expected, "original file SHA")
    need(path.is_file() and not path.is_symlink() and path.stat().st_size <= 8 * 1024 * 1024,
         "bounded regular JSON file")
    raw = path.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == expected, "original file SHA changed")
    return parse(raw), raw


def write_json(path, value):
    with path.open("x", encoding="utf-8") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def jsonl(stream, value):
    stream.write(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n")


def waveform(path, channels):
    h = hashlib.sha256()
    with wave.open(str(path), "rb") as stream:
        need(stream.getnchannels() == channels and stream.getsampwidth() == 2
             and stream.getcomptype() == "NONE" and stream.getnframes() > 0,
             "original PCM16 capture geometry")
        rate, frames = stream.getframerate(), stream.getnframes()
        need(rate > 0 and (channels == 2 or rate == 16000), "post-AFE must be mono 16 kHz")
        size = 0
        while block := stream.readframes(32768):
            h.update(block)
            size += len(block)
        need(size == frames * channels * 2, "truncated capture WAV")
    return h.hexdigest(), frames, rate


def read_journal(path, pcm, *, mode, block_output=None):
    """Stream the original log; resource journals need not fit in memory."""
    header = None
    end = None
    edge = None
    callbacks = []
    pending = []
    records = blocks = events = samples = 0
    last_time = boundary = 0
    capture_start = capture_after = None
    last_event_frame = -1
    with path.open("rb") as stream:
        while raw := stream.readline(4097):
            need(len(raw) <= 4096 and raw.endswith(b"\n"), "incomplete or oversized original journal row")
            row = parse(raw)
            need(isinstance(row, dict) and row.get("record_index") == records
                 and type(row.get("record_index")) is int, "original record sequence")
            need(end is None, "data after original completion")
            records += 1
            now = integer(row.get("at_ns"), "monotonic timestamp")
            need(now >= last_time, "original clock regressed")
            last_time = now
            kind = row.get("kind")
            if header is None:
                need(kind == "startup" and row.get("schema") == "ssc305-v7-portable-capture-v1"
                     and row.get("mode") == mode and row.get("runtime_status") == 0
                     and type(row.get("runtime_status")) is int
                     and row.get("sample_rate_hz") == 16000
                     and row.get("block_measurement_scope") == BLOCK_SCOPE
                     and row.get("keyword_id") in (1, 2) and type(row.get("keyword_id")) is int,
                     "successful original portable startup required")
                for key in ("session_id", "clock_id"):
                    identifier(row.get(key))
                if mode == "trial":
                    identifier(row.get("case_id"))
                else:
                    need(row.get("case_id") == "", "resource capture has no trial identity")
                for key in ("loaded_pack_sha256", "loaded_binding_sha256", "frontend_sha256", "firmware_sha256"):
                    device.require_sha256(row.get(key), key)
                header = row
                boundary = now
                continue
            need(kind not in ("failure", "discontinuity"), "original acquisition failed; no repair or retry")
            if kind == "callback":
                frame = integer(row.get("frame"), "native frame")
                available = integer(row.get("available_after_sample"), "native sample")
                need(row.get("callback_ns") == now and row.get("clock_id") == header["clock_id"]
                     and row.get("sequence") == events and type(row.get("sequence")) is int
                     and row.get("keyword_id") == header["keyword_id"]
                     and frame > last_event_frame and available == 512 + 160 * frame,
                     "original native callback identity or order")
                item = {key: row[key] for key in ("callback_ns", "clock_id", "sequence", "keyword_id")}
                pending.append((now, available))
                need(len(pending) <= 100, "callbacks exceed one 16000-sample feed")
                if mode == "trial":
                    callbacks.append(item)
                events += 1
                last_event_frame = frame
            elif kind == "block":
                n = integer(row.get("samples"), "actual block samples", 1)
                began = integer(row.get("begin_ns"), "block start")
                elapsed = integer(row.get("processing_ns"), "block processing time")
                first_capture = integer(row.get("capture_first_ns"), "actual capture start")
                after_capture = integer(row.get("capture_after_ns"), "actual capture end")
                need(n <= 16000 and began >= boundary and began <= now
                     and elapsed == now - began and row.get("first_sample") == samples
                     and type(row.get("first_sample")) is int
                     and row.get("session_id") == header["session_id"]
                     and row.get("sequence") == blocks and type(row.get("sequence")) is int
                     and type(row.get("dropped_samples")) is int and row["dropped_samples"] == 0
                     and type(row.get("resets")) is int and row["resets"] == 0,
                     "original block continuity or timing")
                need(header["at_ns"] <= first_capture < after_capture <= began
                     and after_capture - first_capture <= n * 62500
                     and (capture_after is None or first_capture == capture_after),
                     "actual continuous PCM capture interval required")
                if capture_start is None:
                    capture_start = first_capture
                capture_after = after_capture
                need(all(began <= clock <= now and samples < point <= samples + n
                         for clock, point in pending), "callback not within its original feed block")
                pending.clear()
                if block_output is not None:
                    jsonl(block_output, {key: row[key] for key in
                          ("session_id", "sequence", "samples", "processing_ns", "dropped_samples", "resets")})
                samples += n
                blocks += 1
                boundary = now
            elif kind == "source_end":
                observed = integer(row.get("source_end_ns"), "actual source edge")
                need(mode == "trial" and edge is None and not pending
                     and row.get("clock_id") == header["clock_id"]
                     and row.get("alignment") in ("gpio", "loopback")
                     and capture_start is not None and capture_start + 100_000_000 <= observed <= now,
                     "source edge must come from the original synchronized acquisition")
                edge = row
                boundary = now
            elif kind == "complete":
                need(not pending and blocks > 0 and samples > 0
                     and row.get("samples") == samples and type(row.get("samples")) is int
                     and row.get("blocks") == blocks and type(row.get("blocks")) is int
                     and row.get("callbacks") == events and type(row.get("callbacks")) is int
                     and row.get("capture_start_ns") == capture_start
                     and type(row.get("capture_start_ns")) is int
                     and row.get("capture_after_ns") == capture_after
                     and type(row.get("capture_after_ns")) is int
                     and row.get("runtime_status") == 0 and type(row.get("runtime_status")) is int,
                     "complete original counts and runtime return")
                if mode == "trial":
                    need(edge is not None and capture_after >= edge["source_end_ns"] + 750_000_000
                         and all(capture_start <= x["callback_ns"] <= capture_after for x in callbacks),
                         "actual PCM must cover the entire observation window; idle time is not evidence")
                end = row
            else:
                need(False, "unknown or repeated original journal record")
    need(header is not None and end is not None and pcm.stat().st_size == 2 * samples,
         "complete original journal and exact accepted PCM required")
    need(events <= max(0, 1 + (samples - 512) // 160), "more callbacks than native frames")
    return dict(header=header, edge=edge, end=end, callbacks=callbacks,
                records=records, samples=samples, blocks=blocks, event_count=events,
                capture_start_ns=capture_start, capture_after_ns=capture_after,
                pcm_sha256=digest_file(pcm))


def outcome(path, capture, journal_ref, pcm_ref):
    need(path.stat().st_size <= 8192, "bounded original capture outcome")
    data = parse(path.read_bytes())
    expected = dict(schema="ssc305-v7-capture-outcome-v1", status="COMPLETE",
                    capture_status=0, runtime_status=0, journal_write_failed=False,
                    journal_sha256=journal_ref["sha256"], pcm_sha256=pcm_ref["sha256"],
                    records=capture["records"], samples=capture["samples"],
                    blocks=capture["blocks"], callbacks=capture["event_count"])
    need(all(data.get(key) == value and type(data.get(key)) is type(value)
             for key, value in expected.items()), "original capture outcome failed or changed")


def owner_return(root, refs, capture):
    """Independent process exit plus the API return emitted after final I/O."""
    owner_path = root / refs["owner"]["path"]
    stdout_path = root / refs["stdout"]["path"]
    need(owner_path.stat().st_size <= 8192 and stdout_path.stat().st_size <= 4096,
         "bounded original owner and dedicated terminal channel")
    owner = parse(owner_path.read_bytes())
    need(owner.get("schema") == "ssc305-v7-capture-process-owner-v1"
         and owner.get("status") == "PROCESS_TERMINATION_OBSERVED"
         and owner.get("termination") == "exited"
         and type(owner.get("process_exit_code")) is int and owner["process_exit_code"] == 0
         and owner.get("automatic_retry") is False and owner.get("owner_io_errors") == []
         and owner.get("collector_sha256") == digest_file(HERE / "capture_process_owner.py"),
         "original external owner observed failure, signal or incomplete exit")
    tree = owner.get("process_tree")
    need(isinstance(tree, dict) and tree.get("method") == "linux-subreaper-pid-startticks-pidfd-v1"
         and tree.get("dedicated_owner") is True and tree.get("subreaper_enabled") is True
         and tree.get("all_owned_terminated") is True and tree.get("remaining_live") == []
         and tree.get("metadata_errors") == [] and isinstance(tree.get("tracked"), list)
         and len(tree["tracked"]) >= 1, "complete original owned-process termination proof required")
    primary = [row for row in tree["tracked"] if row.get("relation") == "primary_child"]
    need(len(primary) == 1 and type(owner.get("process_pid")) is int
         and primary[0].get("pid") == owner["process_pid"]
         and type(primary[0].get("start_ticks")) is int and primary[0]["start_ticks"] > 0,
         "original owner primary process identity")
    need(set(owner.get("files", {})) == {"journal", "pcm", "outcome", "stdout", "stderr"},
         "complete original owner file bindings")
    for name in ("journal", "pcm", "outcome", "stdout", "stderr"):
        expected = owner["files"][name]
        need(isinstance(expected, dict) and expected.get("sha256") == refs[name]["sha256"]
             and type(expected.get("bytes")) is int
             and expected["bytes"] == (root / refs[name]["path"]).stat().st_size,
             "original owner bytes or hash binding changed")
    try:
        terminal = parse(stdout_path.read_bytes())
    except (ValueError, UnicodeError) as error:
        raise ValueError("one complete original terminal return required; missing or duplicate records rejected") from error
    need(isinstance(terminal, dict)
         and terminal.get("schema") == "ssc305-v7-capture-terminal-return-v1"
         and type(terminal.get("capture_status")) is int and terminal["capture_status"] == 0
         and type(terminal.get("runtime_status")) is int and terminal["runtime_status"] == 0,
         "original final API return failed or is missing")
    for name in ("session_id", "case_id", "mode", "keyword_id", "loaded_pack_sha256", "loaded_binding_sha256"):
        need(terminal.get(name) == capture["header"][name]
             and type(terminal.get(name)) is type(capture["header"][name]),
             "terminal return case/session/candidate binding changed")
    need(all(terminal.get(name + "_sha256") == refs[name]["sha256"]
             for name in ("journal", "pcm", "outcome")), "terminal return original file binding changed")


def assemble(plan_path, plan_pin, index_path, index_pin, source, output):
    need(not output.exists() and output.parent.is_dir(), "new private output directory required")
    output.mkdir(mode=0o700)
    write_json(output / "STARTED.json", dict(schema="ssc305-v7-capture-assembly-start-v1",
               plan_sha256=plan_pin, index_sha256=index_pin, model_calls=0, hardware_calls=0))
    try:
        plan, plan_raw = read_pinned(plan_path, plan_pin)
        index, index_raw = read_pinned(index_path, index_pin)
        cases = device.validate_plan(plan)
        need(plan["setup"]["sample_rate_hz"] == 16000, "capture block rate is post-AFE 16 kHz")
        need(index.get("schema") == "ssc305-v7-portable-capture-index-v2"
             and index.get("plan_sha256") == plan_pin
             and index.get("origin") in ("physical-device", "synthetic-test-fixture")
             and set(index.get("runs", {})) == set(device.WORDS), "exact capture index and declared origin")
        (output / "room-plan.json").write_bytes(plan_raw)
        (output / "capture-index.json").write_bytes(index_raw)
        copied = {}

        def retain(ref):
            original = device.checked_file(source, ref)
            key = ref["path"]
            if key in copied:
                need(copied[key]["sha256"] == ref["sha256"], "one original path has conflicting identities")
                return copied[key]
            relative = "original/" + key
            destination = output / relative
            destination.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
            with original.open("rb") as src, destination.open("xb") as dst:
                shutil.copyfileobj(src, dst, 1024 * 1024)
            need(digest_file(destination) == ref["sha256"], "original changed during retention")
            result = dict(path=relative, sha256=ref["sha256"])
            copied[key] = result
            return result

        def read_capture(spec, mode, block_output=None):
            keys = ("journal", "pcm", "outcome", "owner", "stdout", "stderr")
            need(all(key in spec for key in keys), "original external process owner and terminal channel required")
            refs = {key: retain(spec[key]) for key in keys}
            data = read_journal(output / refs["journal"]["path"], output / refs["pcm"]["path"],
                                mode=mode, block_output=block_output)
            outcome(output / refs["outcome"]["path"], data, refs["journal"], refs["pcm"])
            owner_return(output, refs, data)
            return data

        def binding_matches(header, entry, word):
            need(header["keyword_id"] == device.CANDIDATES[word][1]
                 and header["loaded_binding_sha256"] == entry["loaded_binding_sha256"]
                 and header["loaded_pack_sha256"] == entry["loaded_pack_sha256"]
                 and header["frontend_sha256"] == plan["setup"]["frontend_sha256"]
                 and header["firmware_sha256"] == plan["setup"]["firmware_sha256"],
                 "capture and independently frozen device binding differ")

        evidence = dict(schema="ssc305-v7-callback-evidence-v1", plan_sha256=plan_pin,
                        setup=plan["setup"], origin=index["origin"], runs={},
                        physical_origin_verified=False, shipping_approved=False)
        budget = None
        if "resource_budget" in index:
            evidence["resource_budget"] = retain(index["resource_budget"])
            need(evidence["resource_budget"]["sha256"] == plan.get("resource_budget_sha256"),
                 "G0 budget must be frozen in the room plan")
            budget = parse((output / evidence["resource_budget"]["path"]).read_bytes())
        if "origin_custody" in index:
            evidence["origin_custody"] = retain(index["origin_custody"])
        if any("resources" in run for run in index["runs"].values()):
            need(budget is not None and budget.get("block_measurement_scope") == BLOCK_SCOPE,
                 "BSP G0 must explicitly bind this collector's block measurement scope")
        shared = {}
        resource_sessions = set()
        loaded_packs = set()
        for word in device.WORDS:
            spec = index["runs"][word]
            ref = retain(spec["binding"])
            raw_binding = (output / ref["path"]).read_bytes()
            need(len(raw_binding) == device.RECORD.size, "frozen binding bytes")
            pack_sha = device.RECORD.unpack(raw_binding)[4].decode("ascii")
            entry = dict(binding=ref, startup_status=0, loaded_binding_sha256=ref["sha256"],
                         loaded_pack_sha256=pack_sha)
            device.validate_binding(output, entry, plan, word)
            loaded_packs.add(pack_sha)
            trials = spec["trials"]
            need(isinstance(trials, list) and len(trials) == len(cases), "complete planned trial denominator")
            seen = set()
            raw_captures = set()
            trial_path = output / (word + "-trials.jsonl")
            with trial_path.open("x", encoding="utf-8") as dest:
                for trial in trials:
                    ident = trial["case_id"]
                    need(ident in cases and ident not in seen, "unknown or repeated captured trial")
                    seen.add(ident)
                    case = cases[ident]
                    need(trial["observed"] == {key: case[key] for key in
                         ("distance_m", "bearing_deg", "state", "room", "background_db", "device_playback")}
                         and trial["mother_sha256"] == case["mother_sha256"], "actual acquisition metadata differs")
                    capture = read_capture(trial, "trial")
                    header, edge, end = capture["header"], capture["edge"], capture["end"]
                    need(header["case_id"] == ident, "native journal case differs from indexed acquisition")
                    binding_matches(header, entry, word)
                    dual = retain(trial["dual_mic"])
                    afe = retain(trial["afe_output"])
                    pair = waveform(output / dual["path"], 2), waveform(output / afe["path"], 1)
                    need(pair[1][0] == capture["pcm_sha256"] and pair[1][1] == capture["samples"],
                         "recorded runtime input is not the original AFE PCM")
                    need(pair[0] not in raw_captures and shared.setdefault(ident, pair) == pair,
                         "reused acquisition or different PCM across candidates")
                    raw_captures.add(pair[0])
                    duration = capture["capture_after_ns"] - capture["capture_start_ns"]
                    need(all(frames * 1_000_000_000 >= duration * rate for _, frames, rate in pair),
                         "original WAV does not cover the acquisition interval")
                    jsonl(dest, dict(case_id=ident, observed=trial["observed"], mother_sha256=trial["mother_sha256"],
                         loaded_binding_sha256=entry["loaded_binding_sha256"], dual_mic=dual, afe_output=afe,
                         alignment=edge["alignment"], clock_id=header["clock_id"], start_ns=capture["capture_start_ns"],
                         source_end_ns=edge["source_end_ns"], stop_ns=capture["capture_after_ns"], callbacks=capture["callbacks"]))
            need(seen == set(cases), "all original trials required")
            entry["trials"] = dict(path=trial_path.name, sha256=digest_file(trial_path))
            if "resources" in spec:
                resource = spec["resources"]
                blocks = output / (word + "-blocks.jsonl")
                with blocks.open("x", encoding="utf-8") as dest:
                    capture = read_capture(resource, "resource", block_output=dest)
                binding_matches(capture["header"], entry, word)
                session = capture["header"]["session_id"]
                need(session not in resource_sessions and resource["session_id"] == session,
                     "independent original resource session per candidate")
                resource_sessions.add(session)
                soak = retain(resource["runtime_soak"])
                raw_soak = parse((output / soak["path"]).read_bytes())
                need(raw_soak.get("session_id") == session, "soak and actual blocks have different sessions")
                minimum_hours = device.finite(budget["limits"]["min_soak_hours"], "G0 minimum soak hours", 0)
                actual_interval = capture["capture_after_ns"] - capture["capture_start_ns"]
                need(minimum_hours > 0 and actual_interval >= minimum_hours * 3600 * 1_000_000_000,
                     "actual recording interval does not cover G0 soak; idle time cannot substitute")
                entry["resources"] = dict(setup=plan["setup"], session_id=session, block_measurement_scope=BLOCK_SCOPE,
                    captured_interval_ns=actual_interval,
                    runtime_soak=dict(**soak, session_id=session),
                    blocks=dict(path=blocks.name, sha256=digest_file(blocks), session_id=session))
            evidence["runs"][word] = entry
        need(len(loaded_packs) == 2, "independent candidate pack identities")
        write_json(output / "evidence.json", evidence)
        result = dict(schema="ssc305-v7-capture-assembly-v2", status="ASSEMBLED_NOT_PHYSICAL_OR_SHIPPING_APPROVAL",
            plan_sha256=plan_pin, index_sha256=index_pin, evidence_sha256=digest_file(output / "evidence.json"),
            original_files_retained=len(copied), planned_physical_attempts=192, candidate_replays=384,
            origin=index["origin"], physical_origin_verified=False, shipping_approved=False,
            model_calls=0, hardware_calls=0, g5_qualification_verified=False,
            block_measurement_scope=BLOCK_SCOPE)
        write_json(output / "COMPLETED.json", result)
        return result
    except BaseException as error:
        write_json(output / "FAILED.json", dict(schema="ssc305-v7-capture-assembly-failure-v1",
            exception_type=type(error).__name__, reason=str(error), original_files_preserved=True,
            automatic_retry=False, model_calls=0, hardware_calls=0))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "index", "root", "output"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--plan-sha256", required=True)
    parser.add_argument("--index-sha256", required=True)
    args = parser.parse_args()
    report = assemble(args.plan, args.plan_sha256, args.index, args.index_sha256, args.root, args.output)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
