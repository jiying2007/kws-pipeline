"""Diagnose isolated R1 development clips with the host peak trace build."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import math
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_qivw_pair import classify, parse_replay
    from .pcr02_r1_recall import groups, read_clip
else:
    from pcr02_qivw_pair import classify, parse_replay
    from pcr02_r1_recall import groups, read_clip

KEEP = (0, 1027, 1401, 1462, 2093)
WORDS = {1: KEEP[1:], 2: KEEP[3:] * 2}
FOCUS = {"development64": (0, 1, 24, 44), "train": (9,), "near-words": (1, 5),
         "voxcpm": (1,), "cosy": (0, 3)}


def reviewed(root):
    files = [root / "software-closure-20260928" / name / "asr-review.jsonl"
             for name in ("qwen3-holdout", "spark-holdout", "qwen3-train",
                          "scene-train", "qwen-competitor-pilot")]
    files += [root / (name + "-asr-review-20260928.jsonl")
              for name in ("spark-tts", "spark-tts-speed", "cosyvoice-sft", "voxcpm2")]
    files.append(root / "qwen-tts-20260928/qwen3-stage2-asr-review.jsonl")
    verdicts = {}
    for path in files:
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key, value = row["file_sha256"], row["verdict"]
            if value not in ("accepted", "rejected") or verdicts.setdefault(key, value) != value:
                raise ValueError("Invalid or conflicting ASR review")
    by_pcm = {}

    def reader(directory, filename, row):
        pcm = read_clip(directory, filename, row)
        by_pcm[pcm] = verdicts.get(row["file_sha256"], "unmatched")
        return pcm

    for name, rows in groups(root, reader):
        for index, (label, pcm) in enumerate(rows):
            yield name, index, label, pcm, by_pcm[pcm]


def frames(stderr, samples):
    rows = []
    for line in stderr.splitlines():
        if line.startswith(b"R1_PATH "):
            fields = line.split()
            other = int(fields[1])
            scores = list(map(float, fields[2:]))
            if (other in KEEP or not 0 < other < 2601 or len(scores) != 6
                    or not all(map(math.isfinite, scores))):
                raise ValueError("Invalid R1 path trace")
            rows.append(dict(zip(KEEP + (other,), scores)))
    if not rows or len(rows) != (samples - 720) // 480 + 1:
        raise ValueError(f"Unexpected frame count {len(rows)} for {samples} samples")
    return rows


def greedy(rows):
    peaks = []
    last = 0
    for index, row in enumerate(rows):
        token = min(row, key=lambda i: (-row[i], i))
        if token and token != last:
            peaks.append((index, token))
        last = token
    return peaks


def path_loss(rows, word):
    """Minimum summed logit deficit for a CTC path spanning the whole clip."""
    states = [0]
    for token in word:
        states.extend((token, 0))
    costs = [0.] + [math.inf] * (len(states) - 1)
    for row in rows:
        best = max(row.values())
        previous, costs = costs, []
        for i, token in enumerate(states):
            skip = i >= 2 and token and token != states[i - 2]
            start = max(0, i - (2 if skip else 1))
            costs.append(min(previous[start:i + 1]) + (best - row[token]))
    return min(costs[-2:])


def veto_flags(rows, end_sample):
    """Score proposed K1 vetoes without changing event state or cooldown."""
    index, remainder = divmod(end_sample - 720, 480)
    if remainder or not 0 < index < len(rows):
        raise ValueError("K1 event does not align to a trace frame")
    row, previous = rows[index], rows[index - 1]
    if min(row, key=lambda i: (-row[i], i)) != 2093:
        raise ValueError("K1 event without a final WO peak")
    return dict(adjacent=min(previous, key=lambda i: (-previous[i], i)) == 1462,
                close_wo=1600 in row and row[2093] - row[1600] <= 0.5)


def probe(case, program):
    name, index, label, pcm, review = case
    word = WORDS[label or 1]  # Near-word negatives are compared against K1.
    for offset in range(30):
        data = bytes(32 * (600 + offset)) + pcm + bytes(8000)
        result = subprocess.run([program.resolve()], input=data, capture_output=True,
                                timeout=30, check=True)
        outcome = classify(label, parse_replay(result, data))
        rows = frames(result.stderr, len(data) // 2)
        peaks = greedy(rows)
        tokens = tuple(token for _, token in peaks)
        matches = [peaks[i + 3][0] - peaks[i][0] for i in range(len(tokens) - 3)
                   if tokens[i:i + 4] == word]
        flags = [veto_flags(rows, event["end_sample"])
                 for event in map(json.loads, result.stdout.splitlines()) if event["keyword_id"] == 1]
        yield dict(group=name, index=index, label=label, review=review, offset=offset, outcome=outcome,
                   k1_vetoes=flags,
                   tokens=tokens, span=min(matches, default=None),
                   loss=round(path_loss(rows, word), 6))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--audit-k1", action="store_true", help="All K1 positives and near-words")
    parser.add_argument("--reviews-only", action="store_true", help="All development verdicts without replay")
    args = parser.parse_args()
    all_cases = list(reviewed(args.root))
    if args.reviews_only:
        for name, i, label, _, review in all_cases:
            print(json.dumps(dict(group=name, index=i, label=label, review=review)))
        return
    cases = [case for case in all_cases if case[1] in FOCUS.get(case[0], ())]
    if len(cases) != 10:
        raise ValueError("Missing diagnostic cases")
    if args.audit_k1:
        cases = [case for case in all_cases if case[2] == 1 or case[0] == "near-words"]
        if len(cases) != 41:
            raise ValueError("Incomplete K1 audit set")
    print(json.dumps(dict(clips=len(cases), phases_ms=30, lead_ms=600, tail_ms=250)))
    if args.dry_run:
        return
    with ThreadPoolExecutor(max_workers=3) as pool:
        for rows in pool.map(lambda case: list(probe(case, args.replay)), cases):
            for row in rows:
                print(json.dumps(row, allow_nan=False))


if __name__ == "__main__":
    main()
