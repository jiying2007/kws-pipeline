"""Per-speaker HI-MIA-CW context and synthetic wake continuations, noncommercial only."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import tarfile

if __package__:
    from . import pcr02_r1_longpair as lp
    from .pcr02_r1_stress import load, verify
    from .pcr02_r1_blocks import FOLDED, PACK
else:
    import pcr02_r1_longpair as lp
    from pcr02_r1_stress import load, verify
    from pcr02_r1_blocks import FOLDED, PACK

GAPS = (0, 240, 720)


def schedule(names, text, count):
    indices = [i for i, name in enumerate(names) if text[Path(name).name] == "你好"]
    if not 0 < count < len(indices):
        raise ValueError("Insufficient greeting coverage")
    return [indices[i*len(indices)//(count+1)] for i in range(1, count+1)]


def assemble(clips, indices, probes, gap):
    if (gap not in GAPS or len(indices) != len(probes) or not indices
            or sorted(set(indices)) != indices or indices[0] < 0 or indices[-1] >= len(clips)-1):
        raise ValueError("Invalid insertion plan")
    choices = dict(zip(indices, probes))
    data, targets = bytearray(), []
    for j, pcm in enumerate(clips):
        if j not in choices:
            data.extend(pcm)
            continue
        # Move silence around the greeting, never move the target or its following audio.
        data.extend(bytes((max(GAPS)-gap)*32))
        data.extend(pcm)
        data.extend(bytes(gap*32))
        start = len(data)//2
        word, audio = choices[j]
        data.extend(audio)
        targets.append((word, start, len(data)//2))
    return data, targets


def held_recordings(root):
    base = root/"himia-hardneg-20260928"
    split = base/"speaker-split.json"
    resource = base/"source-bundles/himia-cw-resource.tgz"
    verify(split, "d9577a42b98748fb0691585117abfdf3722acaf07dd2db489abf092796d758b1")
    verify(resource, "8628c75e6ec534a9458229d5ac5267e696b953b5f905c26f889187f6de1ee4e4")
    roles = json.loads(split.read_bytes())
    train, held = set(roles["train_speakers"]), set(roles["holdout_speakers"])
    with tarfile.open(resource) as archive:
        lines = archive.extractfile("transcription.txt").read().decode().splitlines()
    order, total = lp.names(lines, held, train)
    text = dict(line.split("\t") for line in lines)
    groups, pcm = load(base)
    if (len(held), len(groups), len(order), total) != (15, 15, 7006, 16343) or set(order) != pcm.keys():
        raise ValueError("Incomplete held group")
    seen = set()
    for names in groups.values():
        speaker, = {Path(n).name.split("_")[0] for n in names}
        if speaker in seen or speaker not in held:
            raise ValueError("Speaker overlap")
        seen.add(speaker)
        yield names, text, pcm


def contexts(root):
    for names, text, pcm in held_recordings(root):
        yield [pcm[n] for n in names], schedule(names, text, 10)


def window_counts(result):
    counts = Counter(local_misses=len(result["local"]["missed"]),
                     quiet_misses=len(result["quiet"]["missed"]),
                     quiet_extras=result["quiet"]["extras"])
    for i, label, start, stop, word, first, last in result["local"]["extra_bounds"]:
        cross = label == 2 and word == 1 and first <= start < last <= stop
        counts["cross_k1" if cross else "other_extras"] += 1
        if cross and i in result["local"]["missed"]:
            counts["cross_with_miss"] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--windows", action="store_true", help="Local reset and muted context controls")
    args = parser.parse_args()
    path = args.replay.resolve()
    digest = sha256(path.read_bytes()).hexdigest()
    clean, scenes = lp.load(args.root)
    probes, meta = lp.plans(clean, scenes["far_motor"], repeats=1)
    if Counter(k for k, _ in meta) != {1: 5, 2: 5}:
        raise ValueError("Unexpected target mix")
    groups = list(contexts(args.root))

    def replay(group):
        clips, indices = group
        expected, reports = None, {}
        for name, cases in probes.items():
            for gap in GAPS:
                data, targets = assemble(clips, indices, cases, gap)
                if expected is not None and expected != (len(data), targets):
                    raise ValueError("Target alignment changed")
                expected = (len(data), targets)
                row = dict(samples=len(data)//2, sha256=sha256(data).hexdigest())
                if args.windows:
                    row["controls"] = window_counts(lp.windows(path, data, targets, details=True))
                elif not args.dry_run:
                    row.update(lp.run(path, data, targets))
                    if row["identity"] != [FOLDED, PACK]:
                        raise ValueError("Unexpected model or pack")
                reports[f"{name}/{gap}"] = row
        return reports

    with ThreadPoolExecutor(1 if args.windows else 4) as pool:
        rows = list(pool.map(replay, groups))
    if digest != sha256(path.read_bytes()).hexdigest():
        raise ValueError("Replay changed")
    summary = {}
    for key in rows[0]:
        items = [row[key] for row in rows]
        counts = dict(samples=sum(v["samples"] for v in items),
                      digest=sha256(b"".join(bytes.fromhex(v["sha256"]) for v in items)).hexdigest())
        if args.windows:
            counts["controls"] = sum((v["controls"] for v in items), Counter())
        elif not args.dry_run:
            counts.update(matched=[sum(v["matched"][j] for v in items) for j in range(2)],
                          extras=Counter(w for v in items for w, _ in v["extras"]),
                          affected=sum(bool(v["extras"]) for v in items),
                          missed=[v["missed"] for v in items],
                          cpu_ns=sum(v["cpu_ns"] for v in items),
                          max_rss_kib=max(v["rss_kib"][2] for v in items),
                          late_cpu=sum(v["full_cpu_late"] for v in items))
        summary[key] = counts
    print(json.dumps(dict(replay=digest, dry_run=args.dry_run, windows=args.windows, speakers=len(groups),
                          clips=sum(len(g[0]) for g in groups), targets=meta,
                          summary=summary), sort_keys=True))


if __name__ == "__main__":
    main()
