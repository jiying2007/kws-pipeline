"""Post-fit sensitivity probes. Development diagnostics, no new samples."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]


def variants(torch, pcm, seed):
    import torch.nn.functional as F
    x = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float()/32768
    yield "original", x
    yield "prefix_510ms", F.pad(x, (8160, 0))
    for rate in (95, 105):
        n = round(len(x)*100/rate)
        yield f"rate_{rate}", F.interpolate(x[None,None], size=n, mode="linear",
                                           align_corners=False)[0,0]
    noise = torch.randn(x.shape, generator=torch.Generator().manual_seed(seed))
    noise *= x.norm()/(10*noise.norm())
    yield "white_20dB", (x + noise).clamp(-1, 32767/32768)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--packed", type=Path, required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not (args.output or args.dry_run):
        p.error("use --output or --dry-run")
    sys.path[:0] = [str(ROOT), str(ROOT/"training")]
    import torch
    from frontend import features
    from tools.codex_assets import npu_pair as pair, npu_events, npu_ptq
    torch.set_num_threads(1)
    groups, _ = pair.corpus(args.data)
    ptq = (args.packed/"ptq.json").read_bytes()
    source = json.loads(ptq)["arms"]["ctc"]
    original = json.loads((args.packed/"events.json").read_bytes())
    if original["ptq_sha256"] != pair.sha(ptq):
        raise ValueError("events from a different run")
    rows = groups["development_a"] + groups["development_b"]
    samples = [(r[0]["pcm_sha256"], r[3],
                {name:features(x).numpy() for name,x in variants(torch, r[2], 730+i)})
               for i,r in enumerate(rows)]
    report = dict(tool=pair.sha(Path(__file__).read_bytes()), catalog=pair.CATALOG,
                  scope="derived-observed-development", ptq=pair.sha(ptq), variants={})
    for kind, key in (("packed", "fp32_sha256"), ("qdq", "sha256")):
        runner = npu_ptq.session(pair.bound(args.packed/("ctc."+kind+".onnx"), source[key]))
        control = original["arms"]["ctc"][kind]["traces"]
        metrics = {}
        for i,(digest, label, cases) in enumerate(samples):
            for name, seq in cases.items():
                hits = npu_events.events("ctc", npu_ptq.replay(runner, seq))
                if name == "original" and (control[i]["pcm_sha256"] != digest or
                                           control[i]["events"] != [list(e) for e in hits]):
                    raise ValueError("reference drift")
                m = metrics.setdefault(name, [0, 0, 0])
                if label == 0:
                    m[0] += int(bool(hits))
                else:
                    m[label] += int([h[1] for h in hits] == [label])
        report["variants"][kind] = metrics
        print(kind, metrics)
    if not args.dry_run:
        with args.output.open("x") as f:
            json.dump(report, f, indent=2, allow_nan=False)


if __name__ == "__main__":
    main()
