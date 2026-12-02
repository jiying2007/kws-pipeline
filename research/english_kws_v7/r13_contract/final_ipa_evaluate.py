"""Read sealed four-provider runs. Publish count-only gates; keep bundle and locks private."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import importlib.util
import itertools
import math
import json
import os
from pathlib import Path
import re
import tempfile
import wave

import numpy as np

import english_voxcpm_v7_observe as observer
import final_ipa_score as s
from final_ipa_score import NAMED, OPEN, P, TARGETS, file_hash, object_hash, require


def read(path):
    return json.loads(observer.regular(path))


def write(path, obj):
    with open(path, "x", opener=lambda name, flags: os.open(name, flags, 0o600)) as stream:
        json.dump(obj, stream, ensure_ascii=False, sort_keys=True, allow_nan=False, indent=2)
        stream.write("\n")


def validated_design(d):
    role = d["role"]
    require(d["schema"] == "kws-final-ipa-design-v1" and role in P["roles"] and
            d["protocol_sha256"] == file_hash(s.REGISTRY) and
            isinstance(d["batch_id"], str) and bool(d["batch_id"]), "design registration")
    rows = d["rows"]
    require(len(rows) == P["roles"][role] and len({r["id"] for r in rows}) == len(rows) and
            all(re.fullmatch("[0-9a-f]{32}", r["id"]) for r in rows), "fixed opaque batch")
    require(all(r["condition_id"] in (*NAMED, *OPEN) and all(isinstance(r[k], str) and r[k]
                for k in ("engine", "voice_family")) for r in rows), "registered design labels")
    if role == "formal96":
        require(d["open_phones"] == P["formal_open"], "formal open phrase identities")
    else:
        require(set(d["open_phones"]) == set(OPEN) and
                d["open_phones"]["HEY"] == ["heɪ"], "open speech registration")
    s.registered_strings(d["open_phones"])
    engines = {r["engine"] for r in rows}
    voices = {r["voice_family"] for r in rows}
    cells = Counter((r["engine"], r["voice_family"], r["condition_id"]) for r in rows)
    if role in ("scorer_blind", "scorer_calibration"):
        per_engine = 6 if role == "scorer_blind" else 3
        require(len(engines) == 2 and len(voices) == 2 * per_engine and
                all(len({r["voice_family"] for r in rows if r["engine"] == e}) == per_engine
                    for e in engines) and
                all(cells[e, v, c] == 1 for e, v, _ in cells for c in (*NAMED, *OPEN)),
                "scorer factorial with independent voice families")
        require(all(r.get("partial_family") in TARGETS and bool(r.get("truncation"))
                    for r in rows if r["condition_id"] == "PARTIAL") and
                Counter(r["partial_family"] for r in rows if r["condition_id"] == "PARTIAL") ==
                {k: per_engine for k in TARGETS}, "balanced preregistered truncation")
    elif role.startswith("voxcpm"):
        require(len(engines) == 1 and len(voices) == 2, "two VoxCPM sources")
        for voice in voices:
            rr = [r for r in rows if r["voice_family"] == voice]
            def conditions(arm):
                return Counter(r["condition_id"] for r in rr if r.get("arm") == arm)
            if role == "voxcpm_targets":
                require(conditions("spelling") == conditions("explicit") == dict.fromkeys(TARGETS, 1),
                        "target contrast")
                for word in TARGETS:
                    pair = [r for r in rr if r["condition_id"] == word]
                    require(all(type(r.get("seed")) is int for r in pair) and
                            pair[0]["seed"] == pair[1]["seed"], "paired target seed")
            elif role == "voxcpm_nears":
                nears = set(NAMED) - set(TARGETS)
                require(conditions("explicit") == dict.fromkeys(nears, 1) and
                        conditions("spelling") == dict.fromkeys(nears - {"BOSEN_Z"}, 1),
                        "six explicit and five distinct spelling controls")
                for c in nears:
                    paired = [r for r in rr if r["condition_id"] == c or
                              (c == "BOSEN_Z" and r["condition_id"] == "BOSEN_S" and r["arm"] == "spelling")]
                    require(all(type(r.get("seed")) is int for r in paired) and
                            len({r["seed"] for r in paired}) == 1, "paired near seed")
            else:
                expected = {c: 3 if c in TARGETS else 1 for c in (*NAMED, *OPEN)}
                require(Counter(r["condition_id"] for r in rr) == expected and
                        len({r["parent_id"] for r in rr}) == len(rr), "independent confirmation mothers")
                for word in TARGETS:
                    require({r.get("speed") for r in rr if r["condition_id"] == word}
                            == {"slow", "normal", "fast"}, "independent confirmation speeds")
        if role == "voxcpm_confirmation":
            require(len({r["parent_id"] for r in rows}) == 32 and
                    all(r.get("arm") == "explicit" for r in rows if r["condition_id"] in NAMED),
                    "fresh independent explicit confirmation")
    elif role == "formal96":
        expected = {"MERO": 24, "VOSEN": 24, "BOSEN_S": 8, "BOSEN_Z": 8,
                    "MEMO": 8, "NERO": 8, "OPEN_PLAIN": 16}
        require(Counter(r["condition_id"] for r in rows) == expected, "formal type counts")
    return rows


def expected_worker():
    path = s.HERE.parent / "research/synthetic-controls-v7/build_blind.py"
    spec = importlib.util.spec_from_file_location("frozen_worker_builder", path)
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    with tempfile.TemporaryDirectory() as td:
        output = Path(td) / "worker"
        builder.build(output)
        return {p.name: file_hash(p) for p in output.iterdir()}


def read_native(root, design_path, design_pin):
    blind = root / "controls/blind"
    manifest = blind / "manifest.json"
    source = read(manifest)["rows"]
    ids = [r["id"] for r in source]
    require(len(set(ids)) == len(ids) and len({r["pcm_sha256"] for r in source}) == len(ids)
            and all(re.fullmatch("[0-9a-f]{32}", i) for i in ids), "independent anonymous inputs")
    require(set(p.name for p in blind.iterdir()) == {"manifest.json", *(i + ".wav" for i in ids)}
            and all(set(r) == {"id", "pcm_sha256", "samples", "wav_sha256"} for r in source),
            "blind input exposure")
    worker = expected_worker()
    captures = {i: {} for i in ids}
    logit_sha256 = {}
    tokens, labels = s.vocabulary(root / "weights/phoneme/vocab.json")
    for row in source:
        path = blind / (row["id"] + ".wav")
        require(file_hash(path) == row["wav_sha256"], "WAV digest")
        with wave.open(str(path), "rb") as stream:
            require((stream.getframerate(), stream.getsampwidth(), stream.getnchannels(), stream.getnframes())
                    == (16000, 2, 1, row["samples"]), "PCM format")
            pcm = stream.readframes(stream.getnframes())
            require(len(pcm) == row["samples"] * 2 and hashlib.sha256(pcm).hexdigest() == row["pcm_sha256"],
                    "PCM digest")
    # Complete all four native-seal and waveform checks before opening the intent map.
    for provider in P["observers"]:
        home = root / "observations" / provider
        pre = read(home / "preflight.json")
        require(pre["provider"] == provider and pre["rows"] == len(ids) and pre["manifest"] == file_hash(manifest)
                and pre["network_connect_denied"] is True and pre["training"] is False and
                pre["identity"] == observer.identity(provider) and pre["worker_files"] == worker and
                pre["runtime_lock"] == file_hash(s.HERE / "runtime-locks" / f"voxcpm-{provider}.txt")
                and bool(read(home / "model-lock.json")), "unregistered observer preflight")
        seal = read(home / "sealed.json")["rows"]
        require([record["id"] for record in seal] == ids, "native seal ordering")
        for row, record in zip(source, seal, strict=True):
            i, pcm = row["id"], row["pcm_sha256"]
            capture = home / (i + ".capture.json")
            sha = file_hash(capture)
            raw = read(capture)
            require(record == {"id": i, "input": pcm, "capture": sha} and raw["input"] == pcm and
                    read(home / (i + ".started.json")) == {"input": pcm, "attempts": 1} and
                    read(home / (i + ".returned.json")) == {"input": pcm, "native_return": True},
                    "native receipt binding")
            if provider == "phoneme":
                data = home / (i + ".f32")
                logit_sha256[i] = raw["logits_sha256"]
                require(file_hash(data) == logit_sha256[i], "native logits hash")
                logits = np.fromfile(data, dtype="<f4").reshape(-1, len(tokens))
                frames = logits.argmax(axis=1).tolist()
                decoded = [tokens[t] for t, _ in itertools.groupby(frames) if t not in P["silent_ids"]]
                require(frames == raw["frame_ids"] and decoded == raw["tokens"], "native phone capture")
            else:
                require(isinstance(raw["transcript"], str), "missing ASR native return")
            captures[i][provider] = sha
    require(file_hash(design_path) == design_pin, "design hash")
    design = read(design_path)
    rows = validated_design(design)
    require(set(ids) == {r["id"] for r in rows}, "registered audio universe")
    pcm_by_id = {r["id"]: r["pcm_sha256"] for r in source}
    result = []
    for row in rows:
        i = row["id"]
        raw = observer.regular(root / "observations/phoneme" / (i + ".f32"))
        require(hashlib.sha256(raw).hexdigest() == logit_sha256[i], "sealed logits changed before scoring")
        logits = np.frombuffer(raw, dtype="<f4").reshape(-1, len(labels))
        result.append(s.acoustic_features(logits, labels, design["open_phones"]))
    return design, pcm_by_id, captures, result


def gates(design, evidence, design_pin):
    rr = evidence["rows"]
    cond = [r["condition_id"] for r in rr]
    pred = [r["acoustic_id"] for r in rr]
    engines = [r["engine"] for r in design["rows"]]
    role = design["role"]
    named = {c: sum(t == p == c for t, p in zip(cond, pred)) for c in NAMED}
    false = {c: sum(t != c and p == c for t, p in zip(cond, pred)) for c in TARGETS}
    by_engine = {e: {c: sum(t == p == c and eng == e for t, p, eng in zip(cond, pred, engines))
                     for c in NAMED} for e in sorted(set(engines))}
    counts = {"own_supported": named, "target_false_accepts": false, "by_engine": by_engine}
    if role == "scorer_blind":
        passed = not any(false.values()) and min(named.values()) >= 10 and all(
            min(x.values()) >= 4 for x in by_engine.values())
    elif role == "voxcpm_confirmation":
        passed = not any(false.values()) and all(v == (6 if c in TARGETS else 2) for c, v in named.items())
    elif role in ("voxcpm_targets", "voxcpm_nears"):
        explicit = [i for i, r in enumerate(design["rows"]) if r["arm"] == "explicit"]
        spelling = [i for i, r in enumerate(design["rows"]) if r["arm"] == "spelling"]
        supported = sum(cond[i] == pred[i] for i in explicit)
        wrong = sum(pred[i] in TARGETS and pred[i] != cond[i] for i in explicit)
        # The single shared Bosen spelling arm can support either of its two readings.
        spelled = sum(cond[i] == pred[i] or (cond[i] == "BOSEN_S" and pred[i] == "BOSEN_Z") for i in spelling)
        counts = {"explicit_supported": supported, "explicit_target_false_accepts": wrong,
                  "spelling_supported": spelled}
        passed = supported == len(explicit) and not wrong
    else:
        raise ValueError("no gate published for this role")
    identity = {k: evidence[k] for k in ("role", "batch_id", "protocol_sha256", "scorer_sha256",
                                          "thresholds_sha256")}
    return {"schema": "kws-final-ipa-gate-v1", **identity, "evidence_sha256": object_hash(evidence),
            "design_sha256": design_pin, "planned_rows": len(rr), "receipt_count": 4 * len(rr),
            "passed": passed, "counts": counts}


def private_counts(design, rows):
    groups = {}
    for r, native in zip(design["rows"], rows, strict=True):
        for key in ("engine", "voice_family", "condition_id"):
            counter = groups.setdefault(key, {}).setdefault(r[key], {})
            pair = (r["condition_id"], native["acoustic_id"])
            counter["/".join(pair)] = counter.get("/".join(pair), 0) + 1
    return groups


def serializable(item):
    if isinstance(item, dict):
        return {k: serializable(v) for k, v in item.items()}
    if isinstance(item, float) and not math.isfinite(item):
        return None  # log zero / unreachable sequence in exact CTC
    return item


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__)
    for arg in ("run", "design", "output"):
        a.add_argument("--" + arg, type=Path, required=True)
    a.add_argument("--design-sha256", required=True, help="externally preregistered raw-file hash")
    a.add_argument("--lock", type=Path)
    a.add_argument("--lock-sha256", help="externally frozen calibration lock canonical hash")
    args = a.parse_args(argv)
    design, pcm, receipts, features = read_native(args.run, args.design, args.design_sha256)
    role = design["role"]
    identity = {"protocol_sha256": file_hash(s.REGISTRY), "scorer_sha256": s.scorer_hash()}
    engines = sorted({r["engine"] for r in design["rows"]})
    families = sorted({r["voice_family"] for r in design["rows"]})
    out = args.output
    out.mkdir(mode=0o700, exist_ok=False)
    write(out / "PRIVATE_ACOUSTICS.json", {r["id"]: serializable(f)
                                          for r, f in zip(design["rows"], features, strict=True)})
    if role == "scorer_calibration":
        require(not args.lock and not args.lock_sha256, "calibration is fit once")
        thresholds, counts = s.fit_grid(design, features)
        calibration = {"schema": "kws-final-ipa-calibration-v1", **identity,
                       "batch_id": design["batch_id"], "role": role, "planned_rows": len(features),
                       "receipt_count": sum(len(x) for x in receipts.values()),
                       "design_sha256": args.design_sha256, "receipt_set_sha256": object_hash(receipts),
                       "passed": thresholds is not None, "counts": counts,
                       "planned_named_rows_per_engine": {e: sum(r["engine"] == e and r["condition_id"] in NAMED
                                                                 for r in design["rows"]) for e in engines}}
        write(out / "CALIBRATION.json", calibration)
        if thresholds is None:
            return 2
        lock = {"schema": "kws-final-ipa-thresholds-v1", **identity, "thresholds": thresholds,
                "calibration_design_sha256": args.design_sha256, "engines": engines, "families": families,
                "pcm": sorted(pcm.values()), "ids": sorted(pcm), "batch_id": design["batch_id"]}
        write(out / "THRESHOLDS.json", lock)
    else:
        require(args.lock and args.lock_sha256, "independent frozen thresholds required")
        lock = read(args.lock)
        require(object_hash(lock) == args.lock_sha256 and lock["schema"] == "kws-final-ipa-thresholds-v1"
                and all(lock[k] == v for k, v in identity.items()) and lock["thresholds"] in s.grid()
                and lock["batch_id"] != design["batch_id"] and not set(lock["pcm"]).intersection(pcm.values())
                and not set(lock["ids"]).intersection(pcm), "frozen calibration identity")
        if role == "scorer_blind":
            require(set(engines) - set(lock["engines"]) and not set(families).intersection(lock["families"]),
                    "blind engine/voice separation")
        thresholds = lock["thresholds"]
    rows = []
    for d, f in zip(design["rows"], features, strict=True):
        actual, specific = s.decide(f, thresholds)
        i = d["id"]
        rows.append({"id": i, "pcm_sha256": pcm[i], "condition_id": d["condition_id"],
                     "acoustic_id": actual, "open_condition_id": specific, "receipt_sha256": receipts[i]})
    evidence = {"schema": "kws-final-ipa-evidence-v1", "role": role, "batch_id": design["batch_id"],
                **identity, "thresholds_sha256": object_hash(lock), "rows": rows, "rows_sha256": object_hash(rows)}
    write(out / "FINAL_IPA_EVIDENCE.json", evidence)
    write(out / "PRIVATE_CONFUSION.json", private_counts(design, rows))
    if role not in ("formal96", "scorer_calibration"):
        gate = gates(design, evidence, args.design_sha256)
        write(out / "GATE.json", gate)
        return 0 if gate["passed"] else 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
