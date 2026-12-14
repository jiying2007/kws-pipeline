"""Host CPU QDQ and R1 replay on identical PCM, separated by R4 source split."""
import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import ctypes
import json
import subprocess
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.codex_assets import npu_ptq, npu_pair, pcr02_r1_scenes as scenes
from tools.codex_assets.pcr02_qivw_pair import replay, parse_replay

MODELS = {
    "1212": ("78c5ae42dd837b727e22f496711b9cc522aa69014326b963bc80c1a5ce873368",
             "9098b86c61f6f3ee58c8164d4e89a62ca4832ab0c81e6debe1b3ec45c634ef80"),
    "2026": ("cfc61db2399cd89b839235ec3846f16c1dd5c093bf59c5cdeca2025723f37f9d",
             "bf26ca3db7b6bb73a1dc0368c6961c410c8d50c75d0f40065a4a9b85b9fa95c0"),
}


class Bridge:
    def __init__(self, path):
        import numpy as np
        self.lib = ctypes.CDLL(str(path.resolve()))
        def ptr(dtype):
            return np.ctypeslib.ndpointer(dtype=dtype, flags=("C_CONTIGUOUS", "ALIGNED"))
        self.lib.r4_features.argtypes = (ptr(np.int16), ctypes.c_size_t, ptr(np.float32), ctypes.c_size_t)
        self.lib.r4_decode.argtypes = (ptr(np.float32), ctypes.c_size_t, ptr(np.uint8))

    def features(self, pcm):
        import numpy as np
        if len(pcm) < 800 or len(pcm) % 2 or sys.byteorder != "little":
            raise ValueError("Expected complete PCM16LE frames on a little-endian host")
        samples = np.frombuffer(pcm, dtype=np.int16)
        result = np.empty((1 + (len(samples)-400)//320, 32), dtype=np.float32)
        if self.lib.r4_features(samples, len(samples), result, len(result)) or not np.isfinite(result).all():
            raise ValueError("Frontend failed")
        return result

    def events(self, runner, features):
        import numpy as np
        scores = np.ascontiguousarray(npu_ptq.replay(runner, features), dtype=np.float32)
        if scores.shape != (len(features), 5):
            raise ValueError("Unexpected CTC output")
        ids = np.empty(len(scores), dtype=np.uint8)
        if self.lib.r4_decode(scores, len(scores), ids):
            raise ValueError("CTC decoder failed")
        return [[i, int(word)] for i, word in enumerate(ids) if word]


def prepare(root):
    clean, groups = scenes.load(root)
    corpus, _ = npu_pair.corpus(root / "data-publish/kws-data-20260930")
    refs = corpus["development_a"] + corpus["development_b"]
    roles = {}
    for split, rows in corpus.items():
        for row, _, pcm, word, _ in rows:
            key = row["file_sha256"]
            if key in clean:
                if key in roles or clean[key] != (word, pcm):
                    raise ValueError("Source overlap or PCM mismatch")
                roles[key] = "train" if split == "train" else "development"
    if set(roles) != set(clean) or Counter(roles.values()) != {"train": 12, "development": 8}:
        raise ValueError("Unexpected R4 source allocation")
    sources = dict(original={k: v[1] for k, v in clean.items()}, **groups)
    cases = [(name, roles[k], clean[k][0], pcm) for name, group in sources.items()
             for k, pcm in group.items()]
    return refs, cases


def transfer(root):
    from tools.codex_assets.pcr02_r1_recall import groups
    original = dict(groups(root))
    selected = {"spark": original["development64"][28:]}
    selected.update({name: original[name] for name in ("near-words", "cosy", "voxcpm")})
    training, _ = npu_pair.corpus(root / "data-publish/kws-data-20260930")
    known = {pcm for rows in training.values() for _, _, pcm, _, _ in rows}
    if len(selected["spark"]) != 36 or any(pcm in known for rows in selected.values() for _, pcm in rows):
        raise ValueError("Unexpected transfer corpus or duplicate R4 input")
    return [(name, f"tail_{ms}", word, pcm + bytes(ms * 32)) for ms in (0, 250)
            for name, rows in selected.items() for word, pcm in rows]


def controls(root, refs, bridge):
    runners = {}
    for seed, (model, events) in MODELS.items():
        base = root / ("npu-r4-noise-" + seed) / "dense"
        runner = npu_ptq.session(scenes.verified(base / "ctc.qdq.onnx", model))
        traces = json.loads(scenes.verified(base / "events.json", events))["arms"]["ctc"]["qdq"]["traces"]
        if len(traces) != len(refs) or len(refs) != 12:
            raise ValueError("Incomplete controls")
        for trace, (_, _, pcm, word, _) in zip(traces, refs):
            if trace["pcm_sha256"] != npu_pair.sha(pcm) or trace["label"] != word:
                raise ValueError("Reference identity mismatch")
            actual = bridge.events(runner, bridge.features(pcm))
            if actual != trace["events"]:
                raise ValueError(f"Reference drift {seed} {actual} vs {trace['events']}")
        runners[seed] = runner
    return runners


def paired(word, before, after):
    if not word:
        return Counter(negatives=1, triggered=int(bool(after)), negative_events=len(after),
                       new_trigger=int(not before and bool(after)))
    old, new = before == [word], after == [word]
    return Counter({"k"+str(word): int(new), "targets"+str(word): 1, "lost": int(old and not new),
                    "gained": int(new and not old), "wrong_or_multiple": int(bool(after) and not new)})


def negative_counts(ends, events):
    counts = Counter(events=0, k1=0, k2=0, near_join=0)
    for end, word in events:
        if not 0 < end <= ends[-1] or word not in (1, 2):
            raise ValueError("Invalid negative-stream event")
        index = bisect_right(ends, end - 1)
        counts["events"] += 1
        counts["k" + str(word)] += 1
        if index and end - ends[index - 1] <= 8000:
            counts["near_join"] += 1
    return counts


def near_offsets(root):
    from tools.codex_assets.pcr02_r1_recall import groups
    clips = dict(groups(root))["near-words"]
    if len(clips) != 6 or any(word for word, _ in clips):
        raise ValueError("Expected six confusables")
    return [(str(i), "near", 0, bytes((600 + offset)*32) + pcm + bytes(8000))
            for i, (_, pcm) in enumerate(clips) for offset in range(30)]


def stress(args, bridge, runners):
    from tools.codex_assets.pcr02_r1_stress import load
    groups, clips = load(args.root / "himia-hardneg-20260928")
    counts = defaultdict(Counter)
    samples = 0
    for names in groups.values():
        data, ends = bytearray(), []
        for name in names:
            data.extend(clips[name])
            ends.append(len(data) // 2)
        samples += ends[-1]
        result = subprocess.run([args.replay.resolve()], input=data, capture_output=True,
                                check=True, timeout=300)
        parse_replay(result, data)
        events = [(e["end_sample"], e["keyword_id"]) for e in map(json.loads, result.stdout.splitlines())]
        counts["r1"].update(negative_counts(ends, events))
        features = bridge.features(data)
        for seed, runner in runners.items():
            events = [(400 + frame * 320, word) for frame, word in bridge.events(runner, features)]
            counts[seed].update(negative_counts(ends, events))
    return dict(clips=len(clips), groups=len(groups), samples=samples, counts=counts)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "bridge", "replay"):
        parser.add_argument("--"+key, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--stress", action="store_true", help="Joined HI-MIA-CW negatives, one stream per speaker")
    modes.add_argument("--transfer", action="store_true", help="Other synthesizers and confusables with two tail conditions")
    modes.add_argument("--near-offsets", action="store_true", help="Six confusables with 600 to 629 ms prefix and 250 ms tail")
    args = parser.parse_args()
    refs, cases = prepare(args.root)
    if args.transfer:
        cases = transfer(args.root)
    if args.near_offsets:
        cases = near_offsets(args.root)
    identity = {key: npu_pair.sha(getattr(args, key).read_bytes()) for key in ("bridge", "replay")}
    if args.dry_run:
        print(json.dumps(dict(identity, cases=0 if args.stress else len(cases), controls=len(refs),
                              stress=args.stress, inference=False)))
        return
    import onnxruntime
    bridge = Bridge(args.bridge)
    runners = controls(args.root, refs, bridge)
    if args.stress:
        print(json.dumps(dict(identity, ort=onnxruntime.__version__, controls=len(refs),
                              stress=stress(args, bridge, runners)), sort_keys=True))
        return
    results = defaultdict(lambda: defaultdict(lambda: defaultdict(Counter)))
    with ThreadPoolExecutor(3) as pool:
        jobs = pool.map(lambda case: replay(args.replay, case[-1]), cases)
        for (name, role, word, pcm), baseline in zip(cases, jobs):
            features = bridge.features(pcm)
            arms = {"r1": baseline}
            for seed, runner in runners.items():
                arms[seed] = [w for _, w in bridge.events(runner, features)]
            for arm, hits in arms.items():
                results[role][name][arm].update(paired(word, baseline, hits))
                if args.near_offsets:
                    results[role][name][arm].update(k1_events=hits.count(1), k2_events=hits.count(2))
    print(json.dumps(dict(identity, ort=onnxruntime.__version__, controls=len(refs),
                          cases=len(cases), results=results), sort_keys=True))


if __name__ == "__main__":
    main()
