"""Check one independent development130 paced console run or a device record."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
import sys

if __package__:
    from .pcr02_r1_paced import counters, identity, metrics, verify
    from .pcr02_r1_stream import development_clips
    from .pcr02_field_pair import observed_delivery
else:
    from pcr02_r1_paced import counters, identity, metrics, verify
    from pcr02_r1_stream import development_clips
    from pcr02_field_pair import observed_delivery


def complete_blocks(root):
    clips = development_clips(root)
    data = b"".join(audio for _, audio in clips)
    if len(clips) != 130 or sha256(data).hexdigest() != (
            "e239817c18d0b217974bce70bbf5d3357698b91257e26cf8545bf4746604b842"):
        raise ValueError("Unexpected development stream")
    size = len(data) // 1280 * 1280
    return data[:size], (len(data)-size)//2


def console(data, binary, pcm):
    """Accept CRLF terminal output, not reordered records or repeated runs."""
    lines = data.replace(b"\r\n", b"\n").split(b"\n")
    hashes, events, stats, results = [], [], [], []
    for i, line in enumerate(lines):
        match = re.fullmatch(rb"([0-9a-f]{64})  (/tmp/[A-Za-z0-9_.-]+)/(paced|dev\.pcm)", line)
        if match:
            hashes.append((i, *match.groups()))
        elif line.startswith(b"{"):
            events.append((i, line))
        elif line.startswith((b"paced ", b"paced_metrics ")):
            stats.append((i, line))
        elif line.startswith(b"result="):
            results.append((i, line))
    if len(hashes) != 2 or not events or len(stats) != 2 or len(results) != 1:
        raise ValueError("Missing or duplicate console records")
    a, b = hashes
    if (a[2] in (b"/tmp/.", b"/tmp/..") or a[2] != b[2] or
            (a[1], a[3], b[1], b[3]) != (binary.encode(), b"paced", pcm.encode(), b"dev.pcm")):
        raise ValueError("Mismatched binary or PCM")
    if not (b[0] < events[0][0] <= events[-1][0] < stats[0][0] < stats[1][0] < results[0][0]
            and stats[0][1].startswith(b"paced ") and results[0][1] == b"result=0"):
        raise ValueError("Unexpected result or console order")
    return subprocess.CompletedProcess([], 0, b"".join(v+b"\n" for _, v in events),
                                       b"".join(v+b"\n" for _, v in stats))


def arrivals_before_finish(seq, finish, stats):
    """Minimum later enqueues before completion, allowing worst observed jitter."""
    due = max(0, (finish - stats["max_jitter_ns"] - 1) // 40000000)
    return min(stats["frames"] - seq - 1, due)


def record(data, hashes, expected, observer, cost=False, late=False):
    """Use separately observed device SHA256s, including the closed result file."""
    if tuple(hashes) != (*expected, sha256(data).hexdigest()):
        raise ValueError("Unexpected board file identity")
    rows = data.splitlines(keepends=True)
    if late:
        indices = [i for i, line in enumerate(rows) if line.startswith(b"switches ")]
        if len(indices) != 1 or observer or cost or indices[0] >= len(rows)-1:
            raise ValueError("Missing or ambiguous scheduling counters")
        trace = rows[indices[0]:-1]
        rows = rows[:indices[0]] + rows[-1:]
    tail = 7 if cost else 4 if observer else 3
    if late and rows[-1] == b"result=3\n" and len(rows) >= tail:
        stats = counters(rows[-tail])
        drops = stats["dropped"]
        if (not drops or drops % 16 or stats["high"] != 16
                or not 1 <= stats["resets"] <= drops//16
                or stats["consumed"] + drops != stats["frames"]
                or stats["completion_late"] > stats["consumed"]):
            raise ValueError("Inconsistent overflow counters")
        raise ValueError(f"Paced overflow (result=3): dropped={drops} "
                         f"resets={stats['resets']} consumed={stats['consumed']} "
                         f"max_wait_ns={stats['max_wait_ns']}")
    if (len(rows) <= tail or not all(row.startswith(b"{") for row in rows[:-tail])
            or not rows[-tail].startswith(b"paced ")
            or not rows[1-tail].startswith(b"paced_metrics ")
            or rows[-1] != b"result=0\n"):
        raise ValueError("Missing or malformed paced record")
    result = subprocess.CompletedProcess([], 0, b"".join(rows[:-tail]),
                                         b"".join(rows[-tail:2-tail]))
    if observer:
        return result, rows[2-tail]
    return result, trace if late else None


def lateness(lines, stats, worker):
    """Account by frame. Changes in rusage are correlations, not attribution."""
    def parse(line, tag, size):
        tokens = line.split()
        if len(tokens) != size+1 or tokens[0] != tag or not all(t.isdigit() for t in tokens[1:]):
            raise ValueError("Invalid scheduling row")
        return tuple(map(int, tokens[1:]))

    period = 40000000
    if not lines or len(lines) != stats["completion_late"]+1:
        raise ValueError("Incomplete scheduling trace")
    totals = parse(lines[0], b"switches", 3)
    counts = [0, 0, 0, 0]
    observed = [0, 0, 0]
    previous, prior_end, run, longest = -2, 0, 0, 0
    adjacent = overlap = feed_switched = max_finish = max_gap = 0
    arrivals = 0
    for line in lines[1:]:
        seq, jitter, wait, wall, cpu, vol, invol, minor, major = parse(line, b"late", 9)
        finish = jitter + wait + wall
        if (not previous < seq < stats["frames"] or finish <= period
                or jitter > stats["max_jitter_ns"] or wait > stats["max_wait_ns"]
                or wall > stats["max_feed_ns"] or cpu > stats["max_thread_ns"]
                or (seq-previous)*period+jitter+wait < prior_end):
            raise ValueError("Impossible late frame timing")
        if seq == previous+1:
            adjacent += 1
            overlap += prior_end > period+jitter
            run += 1
        else:
            run = 1
        longest = max(longest, run)
        previous, prior_end = seq, finish
        max_finish = max(max_finish, finish)
        arrivals = max(arrivals, arrivals_before_finish(seq, finish, stats))
        max_gap = max(max_gap, wall-cpu)
        observed[0] += invol > 0
        observed[1] += vol > 0
        observed[2] += minor + major > 0
        feed_switched += wall > period and invol > 0
        kind = 0 if cpu > period else 1 if wall > period else 2 if wait+wall > period else 3
        counts[kind] += 1
    keys = ("cpu_over", "feed_over", "queue_over", "jitter_over")
    if (arrivals > stats.get("high", 16) + stats.get("dropped", 0)
            or counts != [worker[k] for k in keys]
            or (stats["completion_late"] and max_finish != stats["max_finish_ns"])
            or bool(stats["completion_late"]) != (stats["max_finish_ns"] > period)
            or any(not 0 <= total-n <= stats["frames"]-stats["completion_late"]
                   for total, n in zip(totals, observed))):
        raise ValueError("Scheduling totals disagree")
    return dict(all_involuntary=totals[0], all_voluntary=totals[1], all_faults=totals[2],
                late_involuntary=observed[0], late_voluntary=observed[1], late_faults=observed[2],
                slow_involuntary=feed_switched, adjacent=adjacent, previous_busy=overlap,
                longest_run=longest, max_late_wall_minus_cpu_ns=max_gap,
                later_arrivals_lower_bound=arrivals)


def observation(line, samples):
    tokens = line.decode("ascii").split()
    if not tokens or tokens[0] != "repeat":
        raise ValueError("Missing observer")
    fields = {}
    for token in tokens[1:]:
        key, value = token.split("=")
        if key in fields:
            raise ValueError("Duplicate observer field")
        fields[key] = value
    floats = {"last_score", "last_margin"}
    counts = {"samples", "frames", "saved", "scored", "expired", "cancelled",
              "overlaps", "unavailable", "state"}
    if fields.keys() != counts | floats or not all(fields[k].isdecimal() for k in counts):
        raise ValueError("Invalid observer schema")
    obs = {k: float(v) if k in floats else int(v) for k, v in fields.items()}
    if (not all(math.isfinite(obs[k]) for k in floats) or abs(obs["last_score"]) > 1.000001
            or obs["samples"] != samples or obs["frames"] != (samples-720)//480+1
            or not obs["state"] or obs["unavailable"] or obs["scored"] > obs["saved"]):
        raise ValueError("Inconsistent observation")
    return obs


def cost_groups(lines, stats, worker, obs):
    keys = {"blocks", "windows", "late", "slow", "cpu_ns", "max_cpu_ns", "max_finish_ns"}
    groups = {}
    for name, line in zip(("active", "following", "other"), lines):
        tokens = line.decode("ascii").split()
        if tokens[:2] != ["cost", "group=" + name]:
            raise ValueError("Missing cost group")
        fields = {}
        for token in tokens[2:]:
            key, value = token.split("=")
            if key in fields or not value.isdecimal():
                raise ValueError("Invalid cost counter")
            fields[key] = int(value)
        if set(fields) != keys:
            raise ValueError("Incomplete cost group")
        n = fields["blocks"]
        if (fields["slow"] > fields["late"] or fields["late"] > n
                or not fields["max_cpu_ns"] <= fields["cpu_ns"] <= n * fields["max_cpu_ns"]
                or (not n and fields["max_finish_ns"])
                or bool(fields["late"]) != (fields["max_finish_ns"] > 40000000)
                or (fields["windows"] < n if name == "active" else fields["windows"] != 0)):
            raise ValueError("Inconsistent group timing")
        groups[name] = fields
    totals = dict(blocks=stats["consumed"], late=stats["completion_late"], slow=stats["slow"],
                  windows=obs["saved"] + obs["scored"], cpu_ns=worker["feed_cpu_ns"])
    if (len(lines) != 3 or len(groups) != 3
            or groups["following"]["blocks"] > groups["active"]["blocks"]
            or any(sum(g[k] for g in groups.values()) != v for k, v in totals.items())
            or max(g["max_cpu_ns"] for g in groups.values()) != stats["max_thread_ns"]
            or max(g["max_finish_ns"] for g in groups.values()) != stats["max_finish_ns"]):
        raise ValueError("Cost groups disagree with stream")
    return groups


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "paced", "replay"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--record", type=Path, help="Read a completed --record output instead of stdin")
    parser.add_argument("--board-hashes", nargs=3, metavar=("PROGRAM", "PCM", "RECORD"))
    parser.add_argument("--observer", action="store_true", help="Require a repeat observer summary")
    parser.add_argument("--cost", action="store_true", help="Require observer timing groups")
    parser.add_argument("--late", action="store_true", help="Require per-thread scheduling records")
    args = parser.parse_args()
    if args.cost:
        args.observer = True
    if args.late and (args.observer or not args.record):
        parser.error("--late requires a standalone scheduling record")
    if bool(args.record) != bool(args.board_hashes) or (args.observer and not args.record):
        parser.error("Supply --record and --board-hashes together for recorded runs")
    pcm, trimmed = complete_blocks(args.root)
    paths = [args.paced.resolve(strict=True), args.replay.resolve(strict=True)]
    def hashes():
        return [sha256(p.read_bytes()).hexdigest() for p in paths]
    before = hashes()
    if before[0] == before[1]:
        parser.error("Expected distinct programs")
    digest = sha256(pcm).hexdigest()
    report = dict(paced=before[0], replay=before[1], pcm=digest, trimmed_samples=trimmed,
                  frames=len(pcm)//1280, checked=False)
    if args.record:
        raw = args.record.read_bytes()
        result, line = record(raw, args.board_hashes, (before[0], digest), args.observer,
                              args.cost, args.late)
        report["record_sha256"] = args.board_hashes[2]
        if args.observer:
            report["observer"] = observation(line, len(pcm)//2)
    elif not args.dry_run:
        result = console(sys.stdin.buffer.read(), before[0], digest)
    if not args.dry_run:
        ref = subprocess.run([paths[1], "--live-delivery"], input=pcm,
                             check=True, capture_output=True, timeout=120)
        ids, _ = observed_delivery(ref, len(pcm)//2, "block")
        stats = verify(result, ref.stdout, len(pcm)//1280)
        worker = metrics(result, stats, identity(ref))
        if args.late:
            report["lateness"] = lateness(line, stats, worker)
        if args.cost:
            report["cost"] = cost_groups(raw.splitlines()[-4:-1], stats, worker, report["observer"])
        if (hashes() != before or not stats["peak_rss_kib"] or not worker["feed_cpu_ns"]
                or worker["feed_cpu_ns"] > stats["cpu_ns"]):
            raise ValueError("Invalid resource counters or changed artifacts")
        report.update(checked=True, stats=stats, worker=worker, k1=ids.count(1), k2=ids.count(2),
                      event_sha256=sha256(ref.stdout).hexdigest())
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
