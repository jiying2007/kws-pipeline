"""Read-only verification of the R4 IFORD six-run capture bundle."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(ROOT/"training")]
from tools.codex_assets import npu_board as board


def snapshot(text):
    pid, uptime, mem = text.splitlines()[:3]
    channels = {}
    for line in re.findall(r"user_pid[^\n]*\n([^\n]+)", text):
        match = re.fullmatch(r"\s*(\d+)\s+([a-f0-9]+)\s+([a-f0-9]+)\s+(\d+)\s*", line)
        if match:
            channel, current, peak, owner = match.groups()
            if int(channel) in channels or int(current, 16) > int(peak, 16):
                raise ValueError("invalid channel snapshot")
            channels[int(channel)] = (int(current, 16), int(peak, 16), int(owner))
    count = re.search(r"EnChnNum[^\n]*\n\s*48\s+(\d+)", text)
    if (not count or len(channels) != int(count[1]) or not pid.isdigit()
            or 0 not in channels or channels[0][2] != int(pid)
            or not re.search(r"DevPassResetCnt\s+0\s+65535\s+0\s+0\s", text)):
        raise ValueError("unexpected IPU status or application owner")
    return int(pid), float(uptime.split()[0]), int(mem.split()[1]), channels


def application_activity(log, pid):
    """Use Linux stat fields 14, 15 and 22. Never infer frame rate from ticks."""
    stats = []
    for phase in ("before", "during", "after"):
        row = log[phase].splitlines()[-1].split()
        if (len(row) < 22 or row[:2] != [str(pid), "(prog_pcr02)"]
                or row[2] not in ("R", "S", "D")):
            raise ValueError("missing live application stat")
        stats.append((int(row[21]), int(row[13]) + int(row[14])))
    starts, ticks = zip(*stats)
    if len(set(starts)) != 1 or not ticks[0] < ticks[1] < ticks[2]:
        raise ValueError("application changed or no observed CPU progress")
    return dict(start_ticks=starts[0], app_tick_delta=ticks[2]-ticks[0])


def resources(log, guarded=False):
    samples = [snapshot(log[key]) for key in ("before", "during", "after")]
    pid, uptime, mem, channels = zip(*samples)
    active = [[owner for size, _, owner in ports.values() if size == 0x43d80] for ports in channels]
    if (len(set(pid)) != 1 or not uptime[0] < uptime[1] < uptime[2]
            or active[0] or len(active[1]) != 1 or active[2] or active[1][0] == pid[0]
            or any(owner == active[1][0] for _, _, owner in channels[2].values())):
        raise ValueError("unexpected capture lifecycle")
    rss = re.search(r"blocks_requested=713 peak_rss_KiB=(\d+)\s+replay_rc=0\s+51336 ", log["run"])
    if not rss:
        raise ValueError("missing successful exit")
    activity = application_activity(log, pid[0]) if guarded else {}
    return dict(app_pid=pid[0], channels=list(map(len, channels)), available_KiB=mem,
                peak_rss_KiB=int(rss[1]), uptime=uptime, **activity)


def verify_smoke(folder):
    base = folder.parent
    log = json.loads((folder/"smoke.json").read_bytes())
    raw = (folder/"smoke.bin").read_bytes()
    identity = {"runner": base/"ctc_replay-guard", "input": base/"smoke.bin",
                "model": base.parent/"npu-r3-s02-3407/compact.img"}
    if (any(board.sha(path.read_bytes()) != log[k+"_sha256"] for k, path in identity.items())
            or len(raw) != 4*board.RECORD.size
            or log["bad"].splitlines() != ["replay_rc=2", "no_output", str(log["app_pid"])]
            or "replay_rc=0\n288 " not in log["good"]
            or board.sha(raw) + "  " not in log["good"]):
        raise ValueError("invalid guard or smoke evidence")
    return log["app_pid"]


def verify(folder, seed, variant):
    name = str(seed) + "-" + variant
    base = folder.parent
    build = base.parent/("npu-r%d-s02-%d" % (3 if seed == 3407 else 4, seed))
    def read(suffix):
        return (folder/(name+suffix)).read_bytes()
    report = json.loads(read("-report.json"))
    log = json.loads(read(".json"))
    raw = read(".bin")
    ref = (base/("sim-"+name+".json")).read_bytes()
    offline = json.loads((build/"offline.json").read_bytes())
    clips = [{k:r[k] for k in ("pcm", "frames", "label")} for r in offline["results"]]
    model = board.sha((build/"compact.img").read_bytes())
    input_hash = board.sha((base/(variant+".bin")).read_bytes())
    manifest = read(".sha256")
    runner = base/"ctc_replay"
    if board.sha(runner.read_bytes()) != report["capture"]["runner"]:
        runner = base/"ctc_replay-guard"
    capture = board.verify_capture(manifest, runner.read_bytes(), model, input_hash, raw)
    case = "original" if variant == "full" else "white_20dB"
    actual = dict(model=model, input=input_hash, source="trace", variant=case, capture=capture,
                  tool=board.sha(Path(board.__file__).read_bytes()),
                  **board.score(raw, clips, offline["results"], case))
    actual["comparison"] = dict(reference=board.sha(ref), **board.compare_trace(actual, json.loads(ref)))
    if (actual != report or model != offline["model"] or actual["blocks"] != 713
            or manifest.decode().splitlines()[-1] not in log["run"].splitlines()
            or not actual["comparison"]["logits_equal"] or actual["comparison"]["changed_streams"]):
        raise ValueError("capture mismatch " + name)
    timing = actual["ms_p50_p95_p99_max"]
    try:
        health = resources(log, runner.name == "ctc_replay-guard")
    except (ValueError, IndexError) as exc:
        health = dict(health_error=str(exc))
    return dict(name=name, hits=actual["strict_hits"], negatives=actual["negative_clips"],
                stream_events=actual["negative_stream_events"], invoke=timing["invoke"],
                scheduled=timing["scheduled_to_end"], misses=actual["deadline_misses"],
                cpu=actual["cpu_percent_period"], **health)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", required=True, type=Path)
    parser.add_argument("--dry-run", action="store_true", help="always read-only")
    args = parser.parse_args()
    import torch
    torch.set_num_threads(1)
    failed = False
    owners = set()
    for seed in (3407, 1212, 2026):
        for variant in ("full", "noise"):
            try:
                result = verify(args.folder, seed, variant)
            except FileNotFoundError as exc:
                print(seed, variant, "incomplete", Path(exc.filename).name)
                failed = True
                continue
            print(json.dumps(result, allow_nan=False))
            failed |= "health_error" in result or bool(result["misses"])
            owners.add((result.get("app_pid"), result.get("start_ticks")))
    if len(owners) > 1:
        print("inconsistent application identity across captures", file=sys.stderr)
        failed = True
    if any(start is not None for _, start in owners):
        if verify_smoke(args.folder) not in {pid for pid, _ in owners}:
            raise ValueError("smoke PID differs from full replay")
    sys.exit(int(failed))
