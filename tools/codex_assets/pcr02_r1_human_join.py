"""Offline HI-MIA-CW prefix / synthetic K2 joins. No human target or intent labels."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import struct
import tarfile

if __package__:
    from . import pcr02_r1_greeting_gap as greeting, pcr02_r1_tail as tail
    from .pcr02_r1_paths import reviewed
    from .pcr02_r1_rhythm import quiet_cut
else:
    import pcr02_r1_greeting_gap as greeting
    import pcr02_r1_tail as tail
    from pcr02_r1_paths import reviewed
    from pcr02_r1_rhythm import quiet_cut


def edges(pcm):
    """10 ms block energy within 30 dB of peak, keeping one guard block on both sides."""
    if len(pcm) < 320 or len(pcm) % 2:
        raise ValueError("Invalid PCM16")
    energy = [sum(x*x for x in row) for row in struct.iter_unpack("<160h", pcm[:len(pcm)//320*320])]
    peak = max(energy)
    if not peak:
        raise ValueError("No active block")
    active = [i for i, value in enumerate(energy) if value*1000 >= peak]
    return max(0, active[0]-1)*320, min(len(pcm), (active[-1]+2)*320)


def select(names, text, terms, count):
    for term in sorted(terms):
        subset = [n for n in names if text[Path(n).name] == term]
        if len(subset) < count:
            raise ValueError("Incomplete phrase coverage")
        for i in range(count):
            yield term, i, subset[(2*i+1)*len(subset)//(2*count)]


def transfer_targets(root, known):
    extra = [pcm for group, _, label, pcm, verdict in reviewed(root)
             if group == "development64" and label == 2 and verdict == "accepted" and pcm not in known]
    if len(extra) != 10 or len(set(extra)) != 10:
        raise ValueError("Unexpected additional K2 clips")
    return extra


def sources(root, transfer=False):
    base = root/"himia-hardneg-20260928"
    split = base/"speaker-split.json"
    resource = base/"source-bundles/himia-cw-resource.tgz"
    greeting.verify(split, "d9577a42b98748fb0691585117abfdf3722acaf07dd2db489abf092796d758b1")
    greeting.verify(resource, "8628c75e6ec534a9458229d5ac5267e696b953b5f905c26f889187f6de1ee4e4")
    roles = json.loads(split.read_bytes())
    held = set(roles["holdout_speakers"])
    with tarfile.open(resource) as archive:
        lines = archive.extractfile("transcription.txt").read().decode().splitlines()
    order, total = greeting.lp.names(lines, held, set(roles["train_speakers"]))
    text = dict(line.split("\t") for line in lines)
    groups, pcm = greeting.load(base)
    if total != 16343 or len(order) != 7006 or len(groups) != 15 or set(order) != pcm.keys():
        raise ValueError("Unexpected corpus")
    clean, _ = greeting.lp.load(root)
    targets = [x for word, x in clean.values() if word == 2]
    if len(targets) != 5:
        raise ValueError("Missing targets")
    if transfer:
        targets = transfer_targets(root, set(targets))
    seen, rows = set(), []
    for speaker, names in enumerate(groups.values()):
        identity, = {Path(n).name.split("_")[0] for n in names}
        if identity in seen or identity not in held:
            raise ValueError("Speaker mismatch")
        seen.add(identity)
        if transfer:
            prior = {n for _, _, n in select(names, text, greeting.lp.TERMS, 5)}
            names = [n for n in names if n not in prior]
        for term, i, n in select(names, text, greeting.lp.TERMS, len(targets)):
            rows.append((speaker, term, i, pcm[n], targets[i]))
    if len(rows) != 180*len(targets) or len({sha256(r[3]).digest() for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate human clips")
    return rows


def variants(left, right, zero_onset=False):
    # Keep the onset of the active right audio at the same absolute position.
    _, end = edges(left)
    begin, _ = edges(right)
    cut = quiet_cut(right)
    if begin >= cut:
        raise ValueError("Right onset beyond split")
    anchor = ((len(left)+begin+3839)//3840)*3840 + 480*32
    for name, prefix, gap in (("raw", left, begin), ("tight", left[:end], 0),
                              ("gap120", left[:end], 120*32), ("gap480", left[:end], 480*32),
                              ("cut", left[:end], 0), ("left", left[:end], 0),
                              ("right", b"", 0), ("cut_only", b"", 0)):
        head = bytes(anchor-gap-len(prefix))+prefix+bytes(gap)
        if name in ("raw", "right") and not zero_onset:
            # The low-energy lead is still part of the recording. For the
            # paired control remove only the prefix, never the target onset.
            lead = anchor-begin
            yield name, bytes(lead-len(prefix))+prefix+right+bytes(16000), lead//2, anchor//2
            continue
        suffix = right[begin:]
        if name in ("cut", "cut_only"):
            suffix = right[begin:cut]+bytes(len(right)-cut)
        elif name == "left":
            suffix = bytes(len(suffix))
        yield name, head+suffix+bytes(16000), (anchor-gap)//2, anchor//2


def score(events, seam, start):
    words = [w for w, _, _, _ in events]
    return Counter(trials=1, k1=int(1 in words), k2=int(2 in words),
                   single_k2=int(words == [2]), multiple=int(len(words)>1),
                   cross_k1=int(any(w == 1 and b < seam and e > start for w,b,e,_ in events)),
                   cross_k2=int(any(w == 2 and b < seam and e > start for w,b,e,_ in events)))


def evaluate(path, rows, dry_run, transfer=False, zero_onset=False):
    digest, event_digest = sha256(), sha256()
    totals, detail = defaultdict(Counter), defaultdict(Counter)
    by_source = defaultdict(Counter)
    speakers, examples = defaultdict(set), {}
    def one(row):
        speaker, term, i, left, right = row
        for name, pcm, seam, start in variants(left, right, zero_onset):
            if transfer and name not in ("raw", "tight", "right"):
                continue
            if (speaker or term != sorted(greeting.lp.TERMS)[0]) and name in ("right", "cut_only"):
                continue
            events = [] if dry_run else tail.decode(path, pcm)
            yield name, sha256(pcm).digest(), seam, start, events

    def batch(row):
        return row[:3], list(one(row))

    jobs = iter(rows)
    with ThreadPoolExecutor(4) as pool:
        while block := list(islice(jobs, 24)):
            for (speaker, term, i), items in pool.map(batch, block):
                for name, fingerprint, seam, start, events in items:
                    digest.update(fingerprint)
                    counts = Counter(trials=1) if dry_run else score(events, seam, start)
                    totals[name].update(counts)
                    by_source[f"{i}/{name}"].update(counts)
                    if name in ("right", "cut_only"):
                        continue
                    detail[term+"/"+name].update(counts)
                    if not dry_run:
                        event_digest.update(json.dumps(events).encode()+b"\n")
                        if counts["k1"]:
                            speakers[term+"/"+name].add(speaker)
                            examples.setdefault(term+"/"+name, [speaker, i, start, events])
    result = dict(inputs=digest.hexdigest(), totals=totals)
    if not dry_run:
        result.update(detail=detail, by_source=by_source, speakers_k1={k: len(v) for k,v in speakers.items()},
                      examples=examples, main_events=event_digest.hexdigest())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--replay", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--zero-onset", action="store_true",
                        help="Reproduce the earlier zeroed target lead in raw and right controls")
    parser.add_argument("--transfer", action="store_true",
                        help="Evaluate raw and tight on ten other ASR-accepted K2 clips and new prefixes")
    args = parser.parse_args()
    path = args.replay.resolve(strict=True)
    digest = sha256(path.read_bytes()).hexdigest()
    result = evaluate(path, sources(args.root, args.transfer), args.dry_run, args.transfer, args.zero_onset)
    if sha256(path.read_bytes()).hexdigest() != digest:
        raise ValueError("Changed replay")
    if sum(c["trials"] for c in result["totals"].values()) != (3610 if args.transfer else 5410):
        raise ValueError("Incomplete run")
    print(json.dumps(dict(replay=digest, dry_run=args.dry_run, transfer=args.transfer,
                          zero_onset=args.zero_onset, **result), sort_keys=True))


if __name__ == "__main__":
    main()
