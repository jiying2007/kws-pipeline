"""Compare continuous R1 deliveries and frozen Gate39 decisions on identical PCM."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

from tools.codex_assets.iford_joint37 import inputs, bench
from tools.codex_assets.pcr02_qivw_pair import parse_replay


def deliveries(result, raw):
    ids = parse_replay(result, raw)
    events = []
    for line in result.stderr.splitlines():
        if line.startswith(b"R1_DELIVERY "):
            _, word, sample = line.split()
            end = int(sample)
            if not 0 < end <= len(raw)//2 or (end % 640 and end != len(raw)//2):
                raise ValueError("invalid delivery boundary")
            events.append([(end-1)//640, int(word)])
    if ids != [w for _, w in events] or events != sorted(events, key=lambda e: e[0]):
        raise ValueError("inconsistent delivery trace")
    return events


def paired(spans, left, right):
    result = [dict(both=0, r1_only=0, gate_only=0, neither=0) for _ in range(2)]
    for start, stop, label, _ in spans:
        if label <= 0:
            continue
        a, b = ([w for t, w in events if start <= t < stop] == [label]
                for events in (left, right))
        key = (("neither", "gate_only"), ("r1_only", "both"))[a][b]
        result[label-1][key] += 1
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--replay", type=Path, required=True)
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--model", type=Path, required=True)
    # eSpeak must be initialized only once per process.
    p.add_argument("--suite", choices=("mixed", "repeat", "transfer", "playback", "speech"),
                   required=True)
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    model = sha256(a.model.read_bytes()).hexdigest()
    print("R1 replay", sha256(a.replay.read_bytes()).hexdigest(), "QDQ", model)
    suite = a.suite
    frozen = json.loads((a.baseline / f"board{suite}.json").read_text())
    if frozen["engine"] != "s02" or frozen["recheck_blocks"] != 30:
        raise ValueError("expected Gate39 S02 replay")
    for name, raw, spans, names in inputs(suite):
        row = frozen["results"][name]
        if row["pcm"] != sha256(raw).hexdigest():
            raise ValueError("different PCM")
        stats = row["models"][model]["0.4"]
        gate = stats["events"]
        if any(stats[k] != v for k, v in bench.summary(gate, spans, names).items()):
            raise ValueError("baseline labels or metrics changed")
        if a.dry_run:
            continue
        proc = subprocess.run([a.replay.resolve(), "--live-delivery"], input=raw,
                              capture_output=True, check=True, timeout=300)
        r1 = deliveries(proc, raw)
        print(name, json.dumps(dict(r1=bench.summary(r1, spans, names),
              gate=bench.summary(gate, spans, names), paired=paired(spans, r1, gate))), flush=True)


if __name__ == "__main__":
    main()
