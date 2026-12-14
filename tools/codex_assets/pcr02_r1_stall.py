"""Audit an isolated 19-block stall. A reproduced overflow still exits 3."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess

if __package__:
    from .pcr02_field_pair import observed_delivery
    from .pcr02_r1_paced import counters, identity, metrics
else:
    from pcr02_field_pair import observed_delivery
    from pcr02_r1_paced import counters, identity, metrics


def recovery_delays(row, seq, stats):
    """For the fixed development prefix the first post-stall hit is K1."""
    names = ("resume_ns", "sample", "hit_seq", "hit_ns", "hit_cpu_ns",
             "caught_seq", "caught_ns", "caught_cpu_ns")
    tokens = row.decode("ascii").split()
    if len(tokens) != 9 or tokens[0] != "recovery":
        raise ValueError("Missing recovery counters")
    values = {}
    for name, token in zip(names, tokens[1:]):
        key, value = token.split("=")
        if key != name or not value.isdecimal():
            raise ValueError("Malformed recovery counters")
        values[name] = int(value)
    resume, sample, hit, wall, cpu, caught, elapsed, used = values.values()
    period = 40000000
    target = seq + 19
    offset = (target+1)*period - sample*62500
    block_wait = (hit+1)*period - sample*62500
    floor = max(block_wait, offset)
    delay = offset + resume + wall
    if (not 0 < sample <= (hit+1)*640 or not seq <= hit < stats["frames"]
            or not target <= caught < stats["frames"]
            or not 0 < cpu <= wall or not 0 < used <= elapsed
            or not (caught-target)*period <= resume+elapsed <= (caught-target+1)*period
            or resume+wall < (hit-target)*period
            or (hit <= caught and (wall > elapsed or cpu > used))
            or (hit > caught and (wall < elapsed or cpu < used))
            or not 0 <= delay <= stats["max_event_ns"]
            or resume+19*period > stats["max_finish_ns"]):
        raise ValueError("Impossible recovery timing")
    return dict(values, floor_ns=floor, block_wait_ns=block_wait,
                stall_penalty_ns=floor-block_wait, excess_ns=delay-floor, callback_delay_ns=delay,
                caught_after_due_ns=resume+elapsed)


def check(data, cap, seq, reference, expected, model, recovery=False):
    if cap not in (16, 20) or seq not in (1139, 1195):
        raise ValueError("Unknown stall scenario")
    rows = data.splitlines(keepends=True)
    if recovery:
        if cap != 20 or len(rows) < 5:
            raise ValueError("Recovery requires the 20-slot probe")
        trace = rows.pop(-3)
    dropped = 16 if cap == 16 else 0
    rc = 3 if dropped else 0
    if (len(rows) < 4 or rows[-1] != f"result={rc}\n".encode()
            or rows[-2] != f"stall cap={cap} seq={seq} count=19 ring_bytes={cap*1304}\n".encode()
            or not rows[-3].startswith(b"paced_metrics ") or not rows[-4].startswith(b"paced ")):
        raise ValueError("Wrong injection, capacity or return code")
    events = b"".join(rows[:-4])
    stats = counters(rows[-4])
    worker = metrics(subprocess.CompletedProcess([], rc, events, rows[-3]), stats, model)
    if (events != expected or not reference or (not dropped and events != reference)
            or stats["events"] != len(events.splitlines())
            or stats["frames"] != 1300 or stats["consumed"] != 1300-dropped
            or stats["dropped"] != dropped or stats["resets"] != int(bool(dropped))
            or not min(19, cap) <= stats["high"] <= cap
            or stats["elapsed_ns"] < 52000000000
            or stats["max_finish_ns"] < 760000000
            or not 0 < stats["completion_late"] <= stats["consumed"]
            or stats["max_wait_ns"] + stats["max_jitter_ns"] < 760000000
            or stats["max_finish_ns"] < stats["max_wait_ns"]
            or not stats["peak_rss_kib"]
            or not 0 < worker["feed_cpu_ns"] <= stats["cpu_ns"]):
        raise ValueError("Unexpected stall outcome")
    result = dict(stats=stats, continuous=not dropped, exact_full_stream=events == reference,
                event_sha256=sha256(events).hexdigest(), result=rc)
    if recovery:
        result["recovery"] = recovery_delays(trace, seq, stats)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("pcm", "record", "replay", "binary"):
        p.add_argument("--"+name, type=Path, required=True)
    p.add_argument("--sha256", nargs=3, required=True, metavar=("PCM", "RECORD", "BINARY"))
    p.add_argument("--cap", type=int, choices=(16, 20), required=True)
    p.add_argument("--seq", type=int, choices=(1139, 1195), required=True)
    p.add_argument("--dry-run", action="store_true")
    p.add_argument("--recovery", action="store_true", help="Require 20-slot recovery timing")
    args = p.parse_args()
    pcm, data, binary = (path.read_bytes() for path in (args.pcm, args.record, args.binary))
    if ([sha256(b).hexdigest() for b in (pcm, data, binary)] != args.sha256
            or len(pcm) != 1300*1280 or args.sha256[0] !=
            "f591e1f4288813134adf330fe4c8e217d553056fb46ba84a7913bf522e8c6414"):
        p.error("Unexpected input or artifact identity")
    replay = args.replay.resolve(strict=True)
    digest = sha256(replay.read_bytes()).hexdigest()
    if args.dry_run:
        print(json.dumps(dict(replay=digest, checked=False)))
        return

    def run(audio):
        return subprocess.run([replay, "--live-delivery"], input=audio, capture_output=True,
                              timeout=30, check=True)

    ref = run(pcm)
    ids, ends = observed_delivery(ref, len(pcm)//2, "block")
    expected = ref.stdout
    if args.cap == 16:
        # In-flight callbacks are stale. The retained block starts a new segment.
        prefix = run(pcm[:args.seq*1280])
        suffix = run(pcm[(args.seq+17)*1280:])
        if identity(prefix) != identity(ref) or identity(suffix) != identity(ref):
            p.error("Changed model")
        expected = prefix.stdout + suffix.stdout
    report = check(data, args.cap, args.seq, ref.stdout, expected, identity(ref), args.recovery)
    if args.recovery:
        trace = report["recovery"]
        index = next((i for i, end in enumerate(ends) if end > args.seq*640), None)
        if (index is None or ids[index] != 1 or ends[index] != (trace["hit_seq"]+1)*640
                or json.loads(ref.stdout.splitlines()[index])["end_sample"] != trace["sample"]):
            p.error("Recovery event differs from reference delivery")
    if sha256(replay.read_bytes()).hexdigest() != digest:
        p.error("Changed replay")
    print(json.dumps(dict(report, replay=digest, sha256=args.sha256), sort_keys=True))
    return report["result"]


if __name__ == "__main__":
    raise SystemExit(main())
