"""Read back frozen common-word G1 controls. Never creates training admissions."""
import argparse
import collections
import hashlib
import itertools
import json
import math
from pathlib import Path
import statistics
import struct
import sys


VOCAB = {
    "iot": ("<blank> AA AE AH AO AW AY B CH D DH EH ER EY F G HH IH IY JH "
            "K L M N NG OW OY P R S SH T TH UH UW V W Y Z ZH").split(),
    "maps": ("h# q eh dx iy r ey ix tcl sh ow z s hh aw m t er l w aa hv ae "
             "dcl y axr d kcl k ux ng gcl g ao epi ih p ay v n f jh ax en oy "
             "dh pcl ah bcl el zh uw pau b uh th ax-h em ch nx eng").split(),
}
MODELS = tuple(VOCAB)
SOURCES = {"espeak", "articulatory"}
CUES = {"ɹ": ("R", "r"), "m": ("M", "m"), "v": ("V", "v"),
        "b": ("B", "b"), "s": ("S", "s"), "z": ("Z", "z")}
PINS = ("audio.json", *(f"{name}-{kind}" for name in MODELS
                       for kind in ("blind.json", "ledger.jsonl")))


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def valid_digest(value):
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def strict_json(raw):
    def pairs(items):
        result = {}
        for key, value in items:
            require(key not in result, f"duplicate JSON key: {key}")
            result[key] = value
        return result

    def constant(value):
        raise ValueError(f"nonstandard JSON number: {value}")

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=constant)


def pinned(path, expected):
    require(valid_digest(expected), "invalid SHA-256 pin")
    require(not path.is_symlink() and path.is_file(), f"not a regular evidence file: {path.name}")
    raw = path.read_bytes()
    require(digest(raw) == expected, f"SHA-256 mismatch: {path.name}")
    return raw


def trace_phones(source, raw, tag):
    if source == "articulatory":
        trace = strict_json(raw)
        require(trace["id"] == tag, "trace identity mismatch")
        return trace["phones"]
    entries = [(int(t), sym.lstrip("ˈˌ")) for t, sym in
               (line.split("\t", 1) for line in raw.decode("utf-8").splitlines())]
    speech = [(t, s) for t, s in entries if s]
    end = min((t for t, s in entries if not s and t > speech[-1][0]), default=-1)
    return [{"ipa": s, "t0": t / 1000, "t1": u / 1000}
            for (t, s), u in zip(speech, [t for t, _ in speech[1:]] + [end])]


def indexed(rows, key):
    result = {}
    for row in rows:
        identity = key(row)
        require(identity not in result, "duplicate evidence identity")
        result[identity] = row
    return result


def includes(sequence, word):
    return any(sequence[i:i+len(word)] == word for i in range(len(sequence)-len(word)+1))


def observation(model, raw, n, interval, own, other):
    vocab = VOCAB[model]
    row_bytes = 4 * len(vocab)
    require(type(n) is int and n > 0 and len(raw) == n * row_bytes, "invalid tensor shape")
    a, b = vocab.index(own[0]), vocab.index(other[0])
    t0, t1 = interval
    lo, hi = t0 + .2 * (t1 - t0), t1 - .2 * (t1 - t0)
    sequence, margins, previous = [], [], -1
    for i, row in enumerate(struct.iter_unpack(f"<{len(vocab)}f", raw)):
        require(all(map(math.isfinite, row)), "nonfinite tensor")
        if model == "maps":
            require(abs(sum(row) - 1) <= 1e-5 and min(row) >= 0 and max(row) <= 1,
                    "invalid MAPS probabilities")
        best = max(row)
        winner = row.index(best) if row.count(best) == 1 else -2
        if winner != previous and winner != 0:
            sequence.append("TIE" if winner == -2 else vocab[winner])
        previous = winner
        t = .02 * i if model == "iot" else .0125 + .01 * i
        if lo <= t < hi:
            margins.append(row[a] - row[b])
    direction = "UNKNOWN" if not margins else ("PASS" if statistics.median(margins) > 0 else "FAIL")
    return sequence, direction, includes(sequence, own) and not includes(sequence, other)


def replay(root, pins):
    require(set(pins) == set(PINS), "independent input and observer receipt pins required")
    require(not (root / "local").is_symlink(), "symlinked local evidence directory")
    audio = strict_json(pinned(root / "audio.json", pins["audio.json"]))
    policy = strict_json(pinned(root / "policy.json", audio["policy"]))
    labels = strict_json(pinned(root / "labels.json", audio["label_commit"]))["rows"]
    require(policy["task"] == "KWS-G1-COMMON-WORD-CROSS-OBSERVER-20261218-01",
            "only the frozen common-word development protocol is supported")
    require(all(valid_digest(policy[f"observer_{name}"]) for name in MODELS)
            and policy["observer_iot"] != policy["observer_maps"], "observer identity conflict")
    files = indexed(audio["audio"], lambda row: row[0])
    by_hash = indexed(labels, lambda row: row["sha"])
    require(set(files) == set(by_hash) and len(files) == 80, "wrong frozen audio coverage")
    receipts = {}
    for model in MODELS:
        filename = f"{model}-blind.json"
        receipt = strict_json(pinned(root / filename, pins[filename]))
        require(receipt["audio"] == pins["audio.json"], "observer input freeze mismatch")
        rows = indexed(receipt["rows"], lambda row: row["id"])
        require(set(rows) == set(files), "observer return coverage mismatch")
        filename = f"{model}-ledger.jsonl"
        ledger = [strict_json(line) for line in pinned(root / filename, pins[filename]).splitlines()]
        expected = [
            event for key in files
            for event in ({"id": key, "state": "started"},
                          {"id": key, "state": "returned", "frames": rows[key]["frames"]})
        ]
        require(ledger == expected, "missing, duplicate or mismatched observer ledger entry")
        receipts[model] = rows
    by_cell = indexed(labels, lambda row: tuple(row[k] for k in
                                                ("engine", "voice", "context", "pair", "cue")))
    profiles = [tuple(profile) for profile in policy["profiles"]]
    require(len(set(profiles)) == len(profiles) == 4
            and collections.Counter(source for source, _ in profiles)
            == dict.fromkeys(SOURCES, 2), "wrong source profile coverage")
    pairs = indexed(policy["pairs"], lambda row: row[0])
    require(len(pairs) == 5 and len(by_cell) == 80, "wrong contrast coverage")
    results = []
    for ((source, voice), ctx, pair) in itertools.product(profiles, (0, 1), pairs):
        cell = (source, voice, ctx, pair)
        _, first, second, _, _, tail_iot, tail_maps = pairs[pair]
        require(first != second, "identical planned contrast")
        phones, intervals, outputs = [], [], {model: [] for model in MODELS}
        for cue, alternate in ((first, second), (second, first)):
            row = by_cell[(*cell, cue)]
            tag = row["id"]
            require(tag and all(c.isascii() and (c.isalnum() or c in "-+") for c in tag),
                    "invalid trace name")
            key, count = files[row["sha"]]
            require(type(count) is int and count > 0 and count == row["samples"], "bad sample count")
            pcm = pinned(root / "local" / f"{key}.pcm", key)
            require(len(pcm) == count * 2 and any(pcm), "wrong PCM size or silent word")
            trace = trace_phones(source, pinned(root / "local" / f"{tag}.trace", row["trace"]), tag)
            require(trace == row["phones"] and trace, "trace and labels disagree")
            phone_index = 2 if ctx else 0
            seg = trace[phone_index]
            require(seg["ipa"] == cue and row["interval"] == [seg["t0"], seg["t1"]],
                    "incorrect cue window")
            end = 0
            for item in trace:
                t0, t1 = item["t0"], item["t1"]
                require(math.isfinite(t0) and math.isfinite(t1)
                        and end <= t0 < t1 <= count / 16000, "invalid trace timing")
                end = t1
            intervals.append(row["interval"])
            phones.append([item["ipa"] for item in trace])
            for i, (model, tail) in enumerate(zip(MODELS, (tail_iot, tail_maps))):
                own = [CUES[cue][i], *tail.split()]
                other = [CUES[alternate][i], *tail.split()]
                require(row[f"word_{model}"] == own, "unexpected target word")
                receipt = receipts[model][key]
                raw = pinned(root / "local" / f"{key}.{model}", receipt["scores"])
                seq, local, word = observation(model, raw, receipt["frames"], row["interval"],
                                               own, other)
                require(seq == receipt["seq"], "returned sequence not reproduced by raw scores")
                outputs[model].append((local, word))
        require(len(phones[0]) == len(phones[1])
                and [i for i, (x, y) in enumerate(zip(*phones)) if x != y] == [2 if ctx else 0],
                "not a trace-confirmed single-phone substitution")
        results.append({"source": source, "voice": voice, "context": ctx, "pair": pair,
                        "trace": "MATCHED", "cue_windows_s": intervals,
                        "local": {m: "FAIL" if "FAIL" in [a for a, _ in x]
                                  else "UNKNOWN" if "UNKNOWN" in [a for a, _ in x]
                                  else "PASS" for m, x in outputs.items()},
                        "word": {m: all(b for _, b in x) for m, x in outputs.items()}})
    totals = {}
    for layer, success in (("local", "PASS"), ("word", True)):
        totals[layer] = {m: sum(row[layer][m] == success for row in results) for m in MODELS}
        totals[layer]["joint"] = sum(all(v == success for v in row[layer].values()) for row in results)
    return {"decision": "CONTROL_ONLY", "wake_training_rows": 0, "audio_rows": len(files),
            "trace_matched_pairs": len(results), "acoustic_truth": "NOT_ESTABLISHED",
            "totals": totals, "rows": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("pins", type=Path,
                        help="trusted external JSON with hashes for audio, both returns and ledgers")
    args = parser.parse_args()
    try:
        report = replay(args.root, strict_json(args.pins.read_bytes()))
    except (ValueError, OSError, TypeError, KeyError, IndexError) as exc:
        print(f"REPLAY_REJECTED: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, allow_nan=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    sys.exit(main())
