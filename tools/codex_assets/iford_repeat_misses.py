"""Diagnose missed repeat trials on a frozen continuous development stream."""
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"training")]


def reason(scores, start, end, threshold, events):
    if events == [2]:
        return "hit"
    if events:
        return "wrong" if len(events)==1 else "multiple"
    def candidate(i):
        bg, first, repeat = scores[i]
        return repeat >= threshold and repeat > bg and repeat >= first
    if not any(row[2]>=threshold for row in scores[start:end]):
        return "low"
    peaks = [i for i in range(start,end) if candidate(i)]
    if not peaks:
        return "outscored"
    if not any(i and candidate(i-1) for i in peaks):
        return "isolated"
    return "cooldown"


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--suite", choices=("mixed","repeat"), required=True)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    from tools.codex_assets import iford_bench as bench
    from tools.codex_assets.iford_word_replay import detect
    from tools.codex_assets.iford_factorial import backbone, DILATIONS
    from hashlib import sha256
    import torch
    from frontend import features
    torch.set_num_threads(1)
    raw, spans, _ = bench.inputs(args.suite, ROOT/"build/iford-audit29")
    frames = features(torch.nn.functional.pad(
        torch.frombuffer(bytearray(raw), dtype=torch.int16).float()/32768, (80,0))).T[None]
    for name, row in json.loads((args.root/"summary.json").read_text()).items():
        if not row["budget"]:
            continue
        folder = args.root/name
        meta = json.loads((folder/"train.json").read_text())
        weights = folder/"word.pt"
        if sha256(weights.read_bytes()).hexdigest()!=row["model"]:
            raise ValueError("weights changed")
        if args.dry_run:
            continue
        with torch.no_grad():
            model = backbone(torch,meta["backbone"],meta["width"],meta["repeat_head"]).eval()
            model.load_state_dict(torch.load(weights,map_location="cpu",weights_only=True))
            x = model.stem(frames)
            for d,block in zip(DILATIONS,model.blocks):
                x = (x+block(torch.nn.functional.pad(x,(2*d,0)))).relu()
            scores = model.words(x)[0].T.softmax(1).tolist()
        threshold = row["budget"]["threshold"]/100
        trials = bench.r.split(detect(scores,threshold),spans)
        counts = Counter(reason(scores,2*a,2*b,threshold,trial["events"])
                         for (a,b,label,_),trial in zip(spans,trials) if label==2)
        expected = row["budget"]["noisy"][1] if args.suite=="mixed" else row["budget"]["repeat"]
        if counts["hit"]!=expected:
            raise ValueError("summary drift")
        print(name,dict(counts))


if __name__=="__main__":
    main()
