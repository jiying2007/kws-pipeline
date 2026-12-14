"""Pair R1 scene probes with each source and a duration-matched clean control."""
import argparse
import array
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

if __package__:
    from .pcr02_qivw_pair import classify, replay
    from .pcr02_r1_stream import read_clip
else:
    from pcr02_qivw_pair import classify, replay
    from pcr02_r1_stream import read_clip


SOURCES = (
    ("qwen-tts-20260928/scene-probe-v1", "85cb9ab08650dc6f89a4a886b9ed1b10a835073fcf326583bd85b2ad9a725a7e"),
    ("software-closure-20260928/scene-v2", "00a1d4ff32b2ffcba50ef461a0cf14eff7053b52a5d1ea5aee43a4ba0f0aaa62"),
)


def verified(path, digest):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError("Unexpected manifest: " + path.name)
    return raw


def load(root):
    manifest = verified(root / "qwen-tts-20260928/reviewed-split/mix-qwen-provenance.json",
                        "16a136813a0477c4722ed2a6bf319020d6ee6a7fd5421abd2b6dee0cebdb542e")
    clean = {}
    for item in json.loads(manifest)["audio_files"]:
        name = item["recording"]
        word = {"kw1": 1, "kw2": 2, "repeat": 0, "suffix": 0}[name.split("-")[1]]
        pcm = read_clip(root / "dataset-archive-candidates/qwen3-reviewed-v1/audio", name + ".wav", item)
        clean[item["file_sha256"]] = (word, pcm)
    if Counter(x[0] for x in clean.values()) != {0: 10, 1: 5, 2: 5}:
        raise ValueError("Unexpected clean corpus")
    scenes = defaultdict(dict)
    seen = set()
    for directory, sha in SOURCES:
        base = root / directory
        for line in verified(base / "references.jsonl", sha).splitlines():
            row = json.loads(line)
            key = row["clean_sha256"]
            word, ref = clean[key]
            group = scenes[row["scene_id"]]
            if (key in group or row["keyword_id"] != (word or None)
                    or row["kind"] != ("positive" if word else "confusable")
                    or row["derived_label_unverified"] is not True):
                raise ValueError("Unexpected pair or label")
            pcm = read_clip(base / "audio", Path(row["audio_path"]).name, row)
            digest = hashlib.sha256(pcm).digest()
            if digest in seen or len(pcm) < len(ref):
                raise ValueError("Repeated or shortened scene PCM")
            seen.add(digest)
            group[key] = pcm
    if len(scenes) != 7 or any(group.keys() != clean.keys() for group in scenes.values()):
        raise ValueError("Incomplete scene matrix")
    return clean, scenes


def score(label, control, actual):
    old, new = classify(label, control), classify(label, actual)
    counts = Counter()
    if not label:
        counts["negative_triggers"] = int(bool(actual))
        counts["control_negative_triggers"] = int(bool(control))
    else:
        counts["k" + str(label)] = int(new == "hit")
        counts["control_hits"] = int(old == "hit")
        counts["wrong_or_multiple"] = int(new == "wrong_or_multiple")
        counts["lost"] = int(old == "hit" and new != "hit")
        counts["gained"] = int(old != "hit" and new == "hit")
    return counts


def highpass(pcm):
    """16 kHz PCM16LE, subtract a causal 1/16 exponential average in Q8."""
    samples = array.array("h", pcm)
    if sys.byteorder != "little":
        samples.byteswap()
    mean = 0
    for index, value in enumerate(samples):
        delta = value * 256 - mean
        mean += (delta + 8) // 16
        samples[index] = min(32767, max(-32768, (delta + 128) // 256))
    if sys.byteorder != "little":
        samples.byteswap()
    return samples.tobytes()


def evaluate(program, clean, scenes, filter_probe=False):
    inputs = dict.fromkeys(pcm for _, pcm in clean.values())
    for group in scenes.values():
        for key, pcm in group.items():
            inputs[clean[key][1].ljust(len(pcm), b"\0")] = None
            inputs[pcm] = None
    probes = {}
    if filter_probe:
        for group in scenes.values():
            for pcm in group.values():
                probes[pcm] = highpass(pcm)
        for _, pcm in clean.values():
            probes[pcm] = highpass(pcm)
        inputs.update(dict.fromkeys(probes.values()))
    with ThreadPoolExecutor(3) as pool:
        outcomes = dict(zip(inputs, pool.map(lambda pcm: replay(program, pcm), inputs)))
    result = {}
    for name, group in scenes.items():
        counts = Counter()
        for key, pcm in group.items():
            word, ref = clean[key]
            counts.update(score(word, outcomes[ref.ljust(len(pcm), b"\0")], outcomes[pcm]))
        result[name] = counts
    report = dict(program=hashlib.sha256(program.read_bytes()).hexdigest(),
                  original=Counter(classify(word, outcomes[pcm]) for word, pcm in clean.values()),
                  scenes=result, unique_inputs=len(inputs))
    if filter_probe:
        report["highpass_vs_raw"] = {}
        for name, group in dict(scenes, original={k: v[1] for k, v in clean.items()}).items():
            counts = Counter()
            for key, pcm in group.items():
                counts.update(score(clean[key][0], outcomes[pcm], outcomes[probes[pcm]]))
            report["highpass_vs_raw"][name] = counts
    return report


def phase_probe(program, clean, group, baseline=None):
    """One full 30 ms model stride. Same tail for matched clean and scene."""
    def probe(pair):
        key, scene = pair
        word, source = clean[key]
        control = source.ljust(len(scene), b"\0")
        result = dict(index=list(clean).index(key), word=word)
        for name, data in (("control", control), ("scene", scene)):
            def successes(exe):
                offsets = set()
                for ms in range(30):
                    ids = replay(exe, bytes(32 * (600 + ms)) + data + bytes(8000))
                    if ids == ([word] if word else []):
                        offsets.add(ms)
                return offsets
            new = successes(program)
            result[name] = len(new) if word else 30 - len(new)
            if baseline is not None:
                old = successes(baseline)
                result[name + "_fixed_ms"] = sorted(new - old)
                result[name + "_regressed_ms"] = sorted(old - new)
        return result
    with ThreadPoolExecutor(3) as pool:
        return sorted(pool.map(probe, group.items()), key=lambda row: row["index"])


def path_probe(program, clean, group):
    if __package__:
        from .pcr02_r1_paths import probe
    else:
        from pcr02_r1_paths import probe

    def inspect(case):
        rows = list(probe(case, program))
        complete = [r for r in rows if r["span"] is not None]
        return dict(index=case[1], word=case[2], exact_path=len(complete),
                    missed_with_path=sum(r["outcome"] == "miss" for r in complete),
                    outcomes=Counter(r["outcome"] for r in rows))

    cases = [("scene", i, word, group[key], "derived") for i, (key, (word, _))
             in enumerate(clean.items()) if word]
    with ThreadPoolExecutor(3) as pool:
        return list(pool.map(inspect, cases))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--replay", action="append", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--highpass", action="store_true", help="Compare a causal high-pass probe against unfiltered PCM")
    parser.add_argument("--phase", metavar="SCENE", help="Sweep one scene and matched controls across a model stride")
    parser.add_argument("--baseline", type=Path, help="Report paired phase gains and regressions relative to this replay")
    parser.add_argument("--paths", action="store_true", help="Inspect positive greedy paths with a peak-trace build and --phase")
    args = parser.parse_args()
    clean, scenes = load(args.root)
    if args.baseline and (not args.phase or args.paths):
        parser.error("--baseline requires --phase without --paths")
    if args.paths and not args.phase:
        parser.error("--paths requires --phase")
    if args.phase is not None and (args.phase not in scenes or args.highpass):
        parser.error("Select one known scene without --highpass")
    if args.dry_run:
        print(json.dumps(dict(sources=len(clean), scenes=len(scenes), inference=False)))
        return
    if not args.replay:
        parser.error("Specify at least one R1 replay binary")
    for program in args.replay:
        if args.paths:
            result = dict(program=hashlib.sha256(program.read_bytes()).hexdigest(), scene=args.phase,
                          paths=path_probe(program, clean, scenes[args.phase]))
        elif args.phase:
            files = [program] + ([args.baseline] if args.baseline else [])
            hashes = [hashlib.sha256(path.read_bytes()).hexdigest() for path in files]
            result = dict(program=hashes[0], scene=args.phase,
                          phases=phase_probe(program, clean, scenes[args.phase], args.baseline))
            if args.baseline:
                result["baseline"] = hashes[1]
            if hashes != [hashlib.sha256(path.read_bytes()).hexdigest() for path in files]:
                raise ValueError("Replay changed during phase sweep")
        else:
            result = evaluate(program, clean, scenes, args.highpass)
        print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
