"""Offline verification of a paired R3 run and its S02 build, without SDK imports."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(ok, message):
    if not ok:
        raise ValueError(message)


def checked(path, sha):
    require(digest(path) == sha, "digest mismatch: " + path.name)


def verify(run, build):
    dense = run / "dense"
    pair = json.loads((run / "pair.json").read_bytes())
    ptq = json.loads((dense / "ptq.json").read_bytes())
    events = json.loads((dense / "events.json").read_bytes())
    manifest = json.loads((build / "artifacts.json").read_bytes())
    source = pair["arms"]["ctc"]
    quant = ptq["arms"]["ctc"]
    require(pair["scope"] == ptq["scope"] == events["scope"] == "observed-synthetic-weak-label-v1"
            and ptq["packed"] and ptq["calibration_split"] == "train", "unexpected experiment")
    checked(run / "ctc.pt", source["checkpoint_sha256"])
    checked(run / "ctc.onnx", source["graph_sha256"])
    checked(run / "pair.json", ptq["pair_sha256"])
    checked(dense / "ctc.packed.onnx", quant["fp32_sha256"])
    checked(dense / "ctc.qdq.onnx", quant["sha256"])
    checked(dense / "ptq.json", events["ptq_sha256"])
    require(manifest["ctc.packed.onnx"] == quant["fp32_sha256"], "wrong ONNX reference")
    for name in ("compact.img", "compact.onnx", "compact_fixed.sim", "compact_float.sim",
                 "float.json", "offline.json"):
        checked(build / name, manifest[name])
    fp, offline = [json.loads((build / f"{phase}.json").read_bytes()) for phase in ("float", "offline")]
    require(fp["fixed"] == manifest["compact_fixed.sim"] and fp["calibration_train_blocks"] == 1550,
            "calibration mismatch")
    ref = events["arms"]["ctc"]["packed"]
    clips = ref["traces"]
    require(len(clips) == 12 and sorted(c["label"] for c in clips) == [0]*6+[1]*3+[2]*3
            and len({c["pcm_sha256"] for c in clips}) == 12, "unexpected development coverage")
    for report, phase, name in [(fp, "float", "compact_float.sim"), (offline, "offline", "compact.img")]:
        require(report["phase"] == phase and report["model"] == manifest[name]
                and report["board_tested"] is False and report["sdk"].startswith("S02.")
                and report["reference"] == quant["fp32_sha256"]
                and report["config"] == manifest["npu-iford-ctc.ini"]
                and report["catalog"] == pair["catalog_sha256"] == manifest["catalog.json"]
                and report["tool"] == manifest["npu_iford.py"], "simulator identity mismatch")
        rows = report["results"]
        require(len(rows) == 13 and rows[-1]["label"] == -1 and rows[-1]["frames"] == 597
                and rows[-1]["reference"] == ref["continuous_negative"]
                and sum(r["frames"] for r in rows) == 1413, "stream coverage mismatch")
        for trace, row in zip(clips, rows):
            require((trace["pcm_sha256"], trace["label"], trace["events"]) ==
                    (row["pcm"], row["label"], row["reference"]), "reference trace mismatch")
    require(all(r["actual"] == r["reference"] and r["changes"] == 0 and
                max(r["logit_error"], r["state_error"]) <= .001 for r in fp["results"]),
            "float simulation mismatch")
    require([(r["pcm"], r["frames"]) for r in fp["results"]] ==
            [(r["pcm"], r["frames"]) for r in offline["results"]], "stream identity mismatch")
    rows = offline["results"]
    return dict(seed=pair["recipe"]["seed"], model=offline["model"],
                strict_hits=[sum([word for _, word in r["actual"]] == [i]
                                 for r in rows if r["label"] == i) for i in (1, 2)],
                negative_clips=sum(bool(r["actual"]) for r in rows if r["label"] == 0),
                negative_stream_events=len(rows[-1]["actual"]),
                changed_frames=sum(r["changes"] for r in rows),
                changed_traces=sum(r["actual"] != r["reference"] for r in rows),
                board_tested=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true", help="always read-only")
    args = parser.parse_args()
    print(json.dumps(verify(args.run, args.build), sort_keys=True))
