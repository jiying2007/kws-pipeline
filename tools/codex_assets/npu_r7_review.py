"""Offline admission review. Never contacts a device."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if not __package__:
    sys.path.insert(0, str(ROOT))
from tools.codex_assets import npu_pcm, npu_observer, npu_r7_eval
from tools.codex_assets import pcr02_r1_scenes


def board_delta(report, folder):
    """Convert 0-based complete frame indices to R6 segment sample positions."""
    capture = json.loads((folder/"capture.json").read_text())["device_sha256"]
    if report["offline"] and report["model"] != capture["compact.img"]:
        raise ValueError("different IFORD baseline")
    expected = []
    for run, samples in (("scene", list(npu_observer.scenes())),
                         ("pair", list(npu_pcm.corpus(ROOT/"build/data-publish/kws-data-20260930")))):
        trace = folder/(run+".trace")
        if (npu_pcm.sha(npu_pcm.encode(samples)) != capture[run+".pcm5"]
                or npu_pcm.sha(trace.read_bytes()) != capture[trace.name]):
            raise ValueError("R6 inputs or trace changed")
        expected.extend(npu_observer.timeline(trace, samples)["events"])
    return [i for i, target in enumerate(expected)
            if [[word, 400+frame*320] for frame, word in report["results"][i]["events"]] != target]


def late_blocks(folder, run):
    samples = list(npu_pcm.corpus(ROOT/"build/data-publish/kws-data-20260930"))
    ipu, cpu = folder/(run+".trace"), folder/(run+"-r1.trace")
    capture = json.loads((folder/"capture.json").read_text())
    for path in (ipu, cpu):
        if npu_pcm.sha(path.read_bytes()) != capture["device_sha256"][path.name]:
            raise ValueError("R6 capture mismatch")
    a = npu_observer.timeline(ipu, samples)
    b = npu_pcm.read_trace(cpu, samples, False)
    if a["epoch"] != b["epoch"]:
        raise ValueError("mixed clocks")
    plan = set(npu_pcm.schedule(samples))
    late = {"ipu": [], "r1": []}
    for path, tag, key in [(ipu, "Q", "ipu"), (cpu, "B", "r1")]:
        for line in path.read_text().splitlines():
            kind = line.split()[0]
            if kind != tag and not (key == "ipu" and kind == "Q7"):
                continue
            values = list(map(int, line.split()[1:]))
            stream, end = values[:2]
            if (stream, end) not in plan:
                continue
            detail = {}
            if key == "ipu":
                lag, elapsed, work = values[4:7]
                if kind == "Q7":
                    detail = dict(producer_ns=values[7], handoff_ns=lag-values[7])
            else:
                wall, elapsed, work = values[-3:]
                lag = elapsed-wall
            if elapsed > 40000000:
                late[key].append(dict(stream=stream, end=end, lag_ns=lag, elapsed_ns=elapsed,
                                      work_ns=work, remainder_ns=elapsed-lag-work, **detail))
    if (len(late["ipu"]), len(late["r1"])) != (a["misses"], b["misses"]):
        raise ValueError("inconsistent schedule")
    return late


def admission(base, candidate):
    if base["bridge"] != candidate["bridge"] or base["offline"] != candidate["offline"]:
        raise ValueError("frontend or backend mismatch")
    def signature(report):
        return [(r["name"], r["label"], r["pcm"]) for r in report["results"]]
    if signature(base) != signature(candidate):
        raise ValueError("not paired")
    a, b = [npu_r7_eval.score(r["results"]) for r in (base, candidate)]
    reasons = []
    def hits(v):
        return v[0]+v[1]
    for key, before in a.items():
        after = b[key]
        if after[2] > before[2] or after[3] > before[3]:
            reasons.append(key+":extra_event")
        if hits(after) < hits(before):
            reasons.append(key+":lost_hits")
    playback = ("mid_media_v2", "rear_playback")
    if sum(hits(b[k])-hits(a[k]) for k in playback) <= 0:
        reasons.append("no_playback_gain")
    return reasons


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", type=Path, required=True)
    p.add_argument("--candidate", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path)
    p.add_argument("--simulation", type=Path, help="cross-check IFORD 1212 against R6 captures")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if not args.output and not args.dry_run:
        p.error("--output required")
    base = json.loads(args.base.read_text())
    expected = [(name, label, npu_pcm.sha(pcm)) for name, label, pcm in npu_r7_eval.probes()]
    if len(expected) != 174 or len(set(x[2] for x in expected[66:120])) != 54:
        raise ValueError("incomplete transfer set")
    _, matrix = pcr02_r1_scenes.load(ROOT/"build")
    scene_hashes = {npu_pcm.sha(audio) for group in matrix.values() for audio in group.values()}
    if scene_hashes.intersection(x[2] for x in expected[66:]):
        raise ValueError("scene leakage")
    def verify(data):
        if expected != [(r["name"], r["label"], r["pcm"]) for r in data["results"]]:
            raise ValueError("invalid baseline probes")
        if data["scores"] != npu_r7_eval.score(data["results"]):
            raise ValueError("score drift")
    verify(base)
    if not base["offline"] and base["model"] != npu_r7_eval.pair.MODELS["1212"][0]:
        raise ValueError("unexpected QDQ baseline")
    report = {"base": base["model"], "offline": base["offline"], "reject": {},
              "late": {run: late_blocks(ROOT/"build/npu-r6-observer", run)
                       for run in ("pair", "guard")}}
    for path in args.candidate:
        model = json.loads(path.read_text())
        verify(model)
        report["reject"][model["model"]] = admission(base, model)
    if args.simulation:
        sim = json.loads(args.simulation.read_text())
        verify(sim)
        if not sim["offline"] or sim["bridge"] != base["bridge"]:
            raise ValueError("incompatible simulator evidence")
        folder = ROOT/"build/npu-r6-observer"
        report["base_vs_board"] = board_delta(base, folder)
        report["sim_vs_board"] = board_delta(sim, folder)
    if not args.dry_run:
        with args.output.open("x") as out:
            json.dump(report, out, indent=2)
    print(report)


if __name__ == "__main__":
    main()
