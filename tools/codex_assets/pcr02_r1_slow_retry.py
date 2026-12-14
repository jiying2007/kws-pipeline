"""Host comparison of callback positions and optional slow-repeat proposals."""
import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess

if __package__:
    from . import pcr02_r1_soak as soak
else:
    import pcr02_r1_soak as soak, pcr02_r1_xiao_probe as xiao


def parse(output, samples, expected):
    lines = output.splitlines()
    if not lines or not lines[-1].startswith("END "):
        raise ValueError("Missing end")
    n, frames, hits, triggers, skipped, attempts, accepted, pending, size = map(int, lines[-1].split()[1:])
    if (n != samples or n < 720 or frames != (n-720)//480+1 or
            triggers != skipped + attempts + pending or skipped < 0 or
            pending not in (0, 1) or size < 108800):
        raise ValueError("Invalid accounting")
    primary, added, costs = [], [], []
    last = 0
    for line in lines[:-1]:
        fields = line.split()
        if len(fields) == 3 and fields[0] == "HIT":
            word, pos = map(int, fields[1:])
            primary.append((word, pos))
        elif len(fields) == 9 and fields[0] == "RETRY":
            stop, pos, count, word, end, ok = map(int, fields[1:7])
            total, worst = map(float, fields[7:])
            if (stop < 720 or (stop-720) % 480 or not stop <= pos < stop+640 or
                    count < 0 or (count == 0 and (word or end)) or
                    (count > 0 and (word not in (1, 2) or not 0 < end <= 26880)) or
                    ok != int(count == 1 and word == 2 and end >= 20480) or
                    not math.isfinite(total) or not 0 <= worst <= total):
                raise ValueError("Invalid retry")
            costs.append((total, worst))
            if ok:
                added.append((2, pos))
        else:
            raise ValueError("Unexpected output")
        if not 0 < pos <= samples or pos < last or (pos != samples and pos % 640):
            raise ValueError("Invalid block")
        last = pos
    if (primary != expected or hits != len(primary) or attempts != len(costs)
            or accepted != len(added)):
        raise ValueError("Changed primary or event count")
    return added, costs


def paced_summary(output):
    """Validate the four adjacent synthetic controls and the measured counters."""
    lines = output.splitlines()
    slow = None
    if len(lines) == 8 and lines[4].startswith("SLOW "):
        slow = lines.pop(4).split()[1:]
    if len(lines) != 7 or not lines[4].startswith("WORK ") or not lines[6].startswith("PACE "):
        raise ValueError("Missing paced counters")
    added, costs = parse("\n".join(lines[:4] + [lines[5]]), 211200, [(2, 99840), (1, 131200)])
    if added != [(2, 64640), (2, 201600)] or lines[5].split()[3:9] != ["2", "2", "0", "2", "2", "0"]:
        raise ValueError("Unexpected adjacent events")
    windows = [(int(row.split()[1]), int(row.split()[5])) for row in lines[:4]
               if row.startswith("RETRY ")]
    if windows != [(64560, 25200), (201360, 25200)]:
        raise ValueError("Changed adjacent retry window or endpoint")
    work, delayed, retry_max, other_max = map(int, lines[4].split()[1:])
    blocks, total, peak, wall, elapsed, heavy, late, rss = map(int, lines[6].split()[1:])
    if (blocks != 330 or not 0 < work < blocks or not 0 <= delayed <= work
            or not 0 <= late-delayed <= blocks-work or not 0 <= heavy <= blocks
            or min(retry_max, other_max, wall, rss) <= 0 or elapsed < wall
            or max(retry_max, other_max) != peak or not peak <= total <= blocks*peak
            or bool(heavy) != (peak > 40000000) or bool(late) != (elapsed > 40000000)):
        raise ValueError("Inconsistent paced timing")
    details = {}
    if slow is not None:
        index, scheduled, missed, start, cpu, duration = map(int, slow)
        if (not 0 <= index < blocks or scheduled not in (0, 1) or not 0 <= missed <= late
                or start < 0 or start + duration != elapsed or not 0 < duration <= wall
                or not 0 <= cpu <= (retry_max if scheduled else other_max)
                or (start > 40000000 and missed == 0)
                or (late and (delayed if scheduled else late-delayed) == 0)):
            raise ValueError("Inconsistent slowest block")
        details["slowest"] = dict(index=index, scheduled=bool(scheduled), start_ms=start/1e6,
                                  cpu_ms=cpu/1e6, duration_ms=duration/1e6)
        details["started_after_deadline"] = missed
    return dict(cpu_percent=100*total/(blocks*40000000), peak_ms=peak/1e6,
                wall_ms=wall/1e6, max_completion_ms=elapsed/1e6, heavy=heavy, late=late,
                work=work, work_late=delayed, rss_kib=rss, retry_cpu_ms=costs, **details)


def guarded_summary(output):
    """Check the independent runner envelope. It cannot attest a device by itself."""
    lines = output.splitlines()
    if (len(lines) not in (11, 12) or lines[-3] != "EXIT=0" or lines[-1] != "STABLE"):
        raise ValueError("Incomplete or unstable board run")
    times = []
    for line in (lines[0], lines[-2]):
        uptime, idle = map(float, line.split())
        if not all(math.isfinite(x) and x >= 0 for x in (uptime, idle)):
            raise ValueError("Invalid uptime")
        times.append(uptime)
    if times[1] - times[0] < 13.15:
        raise ValueError("Short or discontinuous board run")
    report = paced_summary("\n".join(lines[1:-3]))
    report["guarded_elapsed_s"] = round(times[1]-times[0], 2)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", required=True, type=Path)
    p.add_argument("--sdk", required=True, type=Path)
    p.add_argument("--retry", required=True, type=Path)
    p.add_argument("--long-gap", action="store_true",
                   help="Experiment with up to 18 and 40 frames between the three K2 peaks")
    p.add_argument("--retry-gap23", action="store_true", help="Allow one extra frame only on exact retry K2")
    p.add_argument("--weak-wo", action="store_true", help="Allow a provisional WO only for retry scheduling")
    p.add_argument("--paired-slow", action="store_true", help="Include the paired long-interval experiment")
    p.add_argument("--stream", choices=("mixed", "negative", "clip43", "adjacent"), default="clip43")
    p.add_argument("--export-adjacent", type=Path, help="New local PCM file for independent paced replay")
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--balanced", action="store_true", help="Distribute work across remaining blocks")
    mode.add_argument("--frame-balance", action="store_true", help="Share frame budget with primary inference")
    reports = p.add_mutually_exclusive_group()
    reports.add_argument("--paced-report", type=Path, help="Compare event and timing rows only")
    reports.add_argument("--board-transcript", type=Path, help="Also require uptime, exit status and stability marker")
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    if args.paired_slow:
        args.long_gap = args.retry_gap23 = args.weak_wo = True
    if args.retry_gap23 and not args.long_gap:
        p.error("--retry-gap23 requires --long-gap")
    if args.weak_wo and not args.retry_gap23:
        p.error("--weak-wo requires --retry-gap23")
    if args.long_gap and (args.paced_report or args.board_transcript):
        p.error("Existing paced records do not identify the long-gap mode")
    sdk, retry = [f.resolve(strict=True) for f in (args.sdk, args.retry)]
    def hashes():
        return [sha256(f.read_bytes()).hexdigest() for f in (sdk, retry)]
    probes = [(w, a) for w, a in soak.development_clips(args.root) if w]
    if (args.export_adjacent or args.paced_report or args.board_transcript) and args.stream != "adjacent":
        p.error("Export and paced reports require the adjacent synthetic controls")
    if args.stream == "adjacent":
        data = b"".join(probes[i][1] for i in (43, 0, 1, 43))
        if len(data) != 422400 or [probes[i][0] for i in (43, 0, 1, 43)] != [2, 2, 1, 2]:
            raise ValueError("Unexpected adjacent inputs")
        # No padding. Remove the scorer's 300 ms allowance at each boundary.
        targets = []
        start = 0
        for i in (43, 0, 1, 43):
            word, clip = probes[i]
            stop = start + len(clip)//2
            targets.append((word, start, stop-4800))
            start = stop
    elif args.stream == "clip43":
        word, clip = probes[43]
        data, targets = clip + bytes(32000), [(word, 0, len(clip)//2)]
    else:
        groups, pcm = soak.load(args.root / "himia-hardneg-20260928")
        data, targets = soak.assemble([pcm[n] for names in groups.values() for n in names],
                                      probes if args.stream == "mixed" else [])
        del pcm
    n = len(data)//2
    report = dict(pcm=sha256(data).hexdigest(), samples=n, binaries=hashes())
    if args.long_gap:
        report["long_gap"] = True
    if args.retry_gap23:
        report["retry_gap23"] = True
    if args.weak_wo:
        report["weak_wo"] = True
    if args.paired_slow:
        report["paired_slow"] = True
    if not args.dry_run:
        reference = subprocess.run([sdk, "--live-timing"], input=data, capture_output=True,
                                   check=True, timeout=1800)
        primary = soak.sdk_score(reference, n, targets if args.stream == "mixed" else [],
                                 soak.sdk_models()[1])["callbacks"]
        schedule = "--frame-balance" if args.frame_balance else "--balanced" if args.balanced else "--spread"
        flags = ["--long-gap"] if args.long_gap else []
        if args.retry_gap23:
            flags.append("--retry-gap23")
        if args.weak_wo:
            flags.append("--weak-wo")
        if args.paired_slow:
            flags.append("--paired-slow")
        result = subprocess.run([retry, schedule, "--warm", *flags],
                                input=data, capture_output=True,
                                check=True, timeout=1800)
        added, costs = parse(result.stdout.decode(), n, primary)
        combined = sorted(primary + added, key=lambda v: v[1])
        report.update(primary=soak.delivery_report(primary, targets, n), proposals=added,
                      combined=soak.delivery_report(combined, targets, n), cpu_ms=costs)
        if args.stream == "adjacent":
            for group in ("primary", "combined"):
                if report[group]["latest_from_clip_end_ms"] is not None:
                    report[group]["latest_from_clip_end_ms"] -= 300
        if hashes() != report["binaries"]:
            raise ValueError("Changed executable")
        if args.export_adjacent or args.paced_report or args.board_transcript:
            if (primary != [(2, 99840), (1, 131200)] or added != [(2, 64640), (2, 201600)]
                    or report["combined"]["extras"] or report["combined"]["missed"]):
                raise ValueError("Adjacent event sequence changed")
            if args.paced_report:
                report["paced"] = paced_summary(args.paced_report.read_text(encoding="ascii"))
            if args.board_transcript:
                report["paced"] = guarded_summary(args.board_transcript.read_text(encoding="ascii"))
            if args.export_adjacent:
                with args.export_adjacent.open("xb") as out:
                    out.write(data)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
