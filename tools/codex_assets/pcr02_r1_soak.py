"""Linux host, joined HI-MIA-CW development stress with no stream resets."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import threading

if __package__:
    from . import pcr02_field_pair as field
    from .pcr02_r1_stream import development_clips
    from .pcr02_r1_stress import load
    from .pcr02_qivw_pair import parse_samples
else:
    import pcr02_field_pair as field
    from pcr02_r1_stream import development_clips
    from pcr02_r1_stress import load
    from pcr02_qivw_pair import parse_samples


def assemble(negatives, probes):
    """Insert a probe after each quantile boundary, leaving both ends negative."""
    if len(negatives) <= len(probes):
        raise ValueError("Need more negatives than probes")
    cuts = {i * len(negatives) // (len(probes) + 1): probe
            for i, probe in enumerate(probes, 1)}
    data = bytearray()
    targets = []
    for i, pcm in enumerate(negatives):
        if i in cuts:
            word, audio = cuts[i]
            start = len(data) // 2
            data.extend(audio)
            targets.append((word, start, len(data) // 2))
        data.extend(pcm)
    return data, targets


def score(result, samples, targets, require_control=True):
    ids = parse_samples(result, samples)
    bounds = [tuple(map(int, line.split()[1:])) for line in result.stderr.splitlines()
              if line.startswith(b"R1_BOUNDS ")]
    if len(bounds) != len(ids) or (require_control and targets and not ids):
        raise ValueError("Missing trace or positive control")
    previous = 0
    hits = set()
    extras = []
    for line, word, (label, a, b) in zip(result.stdout.splitlines(), ids, bounds):
        first, end = 720 + 480*a, 720 + 480*b
        if (a < 0 or a > b or word != label or end <= previous or
                end != json.loads(line)["end_sample"]):
            raise ValueError("Invalid trace")
        previous = end
        for i, (keyword, start, stop) in enumerate(targets):
            if i not in hits and word == keyword and start < first <= stop and end <= stop + 4800:
                hits.add(i)
                break
        else:
            extras.append((word, end))
    return dict(events=len(ids), extras=extras, event_sha256=sha256(result.stdout).hexdigest(),
                matched=[sum(i in hits and row[0] == k for i, row in enumerate(targets))
                         for k in (1, 2)], missed=[i for i in range(len(targets)) if i not in hits],
                bounds_sha256=sha256(json.dumps(bounds).encode()).hexdigest())


def windows(exe, data, targets, *, details=False):
    """Short reset controls preserve both 480-sample grid and 640-sample blocks."""
    def probe(item):
        word, start, stop = item
        left = max(0, start // 1920 * 1920 - 96000)
        right = min(len(data)//2, stop + 16000)
        local = data[left*2:right*2]
        quiet = bytes(2*(start-left)) + data[start*2:stop*2] + bytes(2*(right-stop))
        outcomes = []
        for audio in (local, quiet):
            result = subprocess.run([exe], input=audio, capture_output=True, check=True, timeout=30)
            row = score(result, len(audio)//2, [(word, start-left, stop-left)], require_control=False)
            extra = []
            if row["extras"]:
                trace = [tuple(map(int, line.split()[1:])) for line in result.stderr.splitlines()
                         if line.startswith(b"R1_BOUNDS ")]
                extra = [(w, left + 720 + a*480, left + 720 + b*480) for w, a, b in trace
                         if (w, 720 + b*480) in row["extras"]]
            outcomes.append((bool(row["missed"]), extra))
        return outcomes

    with ThreadPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(probe, targets))
    reports = {}
    for j, mode in enumerate(("local", "quiet")):
        extras = [(i, *targets[i], *event) for i, row in enumerate(results) for event in row[j][1]]
        reports[mode] = dict(missed=[i for i, row in enumerate(results) if row[j][0]],
                             extras=len(extras))
        if details:
            reports[mode]["extra_bounds"] = extras
    return reports


def sample_memory(pid, done, observations):
    # ru_maxrss may inherit the parent high-water mark before exec on Linux.
    status = Path(f"/proc/{pid}/status")
    while not done.wait(1):
        try:
            fields = {line.split()[0]: int(line.split()[1]) for line in status.read_text().splitlines()
                      if line.startswith(("VmRSS:", "RssAnon:"))}
        except (FileNotFoundError, ProcessLookupError):
            return
        if len(fields) == 2:
            observations.append((fields["VmRSS:"], fields["RssAnon:"]))


def sdk_models():
    if __package__:
        from .pcr02_r1_band_fit import MODEL, PACK, XIAO_SHA
    else:
        from pcr02_r1_band_fit import MODEL, PACK, XIAO_SHA
    enhanced = sha256(f"pcr02-xiao-support3-v1:{MODEL}:{XIAO_SHA}".encode()).hexdigest()
    return [(MODEL, PACK), (enhanced, PACK)]


def sdk_score(result, samples, targets, expected):
    ids, ends = field.observed_delivery(result, samples, "block")
    if targets and not ids:
        raise ValueError("Missing SDK positive control")
    stats, = (line for line in result.stderr.splitlines() if line.startswith(b"bytes="))
    for key, value in zip(("model", "pack"), expected):
        if [v for v in stats.decode().split() if v.startswith(key + "=")] != [key + "=" + value]:
            raise ValueError("Unexpected SDK " + key)
    return dict(events=len(ids), callbacks=list(zip(ids, ends)),
                event_sha256=sha256(result.stdout).hexdigest())


def run(exe, data, targets, *, feed_only=False, validate_run=None, sdk_identity=None):
    memory = []
    done = threading.Event()
    with subprocess.Popen([exe, "--live-timing" if feed_only else "--timing"], stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE, stderr=subprocess.PIPE) as p:
        monitor = threading.Thread(target=sample_memory, args=(p.pid, done, memory))
        monitor.start()
        try:
            out, err = p.communicate(data, timeout=1800)
        except BaseException:
            p.kill()
            p.communicate()
            raise
        finally:
            done.set()
            monitor.join()
        result = subprocess.CompletedProcess(p.args, p.returncode, out, err)
        result.check_returncode()
        if validate_run is not None:
            validate_run(result, len(data)//2)
    if sdk_identity is not None:
        report = sdk_score(result, len(data)//2, targets, sdk_identity)
    else:
        report = score(result, len(data)//2, targets)
    if feed_only and sdk_identity is None:
        ids, ends = field.observed_delivery(result, len(data)//2, "block")
        report["callbacks"] = list(zip(ids, ends))
    stats, = (line for line in err.splitlines() if line.startswith(b"bytes="))
    timing, = (line for line in err.splitlines() if line.startswith(b"R1_TIMING "))
    fields = dict(kv.split("=") for kv in (stats + b" " + timing[10:]).decode().split())
    if int(fields["full_blocks"]) != len(data)//1280 or len(memory) < 3:
        raise ValueError("Incomplete block or memory coverage")
    report.update(identity=[fields["model"], fields["pack"]], memory_samples=len(memory))
    for key in ("cpu_ns", "full_blocks", "late", "full_cpu_late", "max_full_cpu_ns", "p99_bin_ms"):
        report[key] = int(fields[key])
    for key, values in zip(("rss_kib", "anon_kib"), zip(*memory)):
        report[key] = [values[0], min(values), max(values), values[-1]]
    return report


def callback_score(callbacks, targets, samples):
    """Use only delivery blocks, without assuming vendor acoustic timestamps."""
    field.validate_delivery([end for _, end in callbacks], len(callbacks), samples)
    previous = 0
    for word, start, stop in targets:
        if word not in (1, 2) or not previous <= start < stop <= samples:
            raise ValueError("Invalid or overlapping delivery windows")
        previous = stop + 4800
    hits, extras = {}, []
    for word, end in callbacks:
        if word not in (1, 2):
            raise ValueError("Invalid keyword")
        for i, (label, start, stop) in enumerate(targets):
            if start < end <= stop + 4800 and word == label and i not in hits:
                hits[i] = end
                break
        else:
            extras.append((word, end))
    return hits, extras


def callback_changes(baseline, candidate, targets, samples):
    """Pair by labeled window even if one side missed a previous target."""
    before, old_extras = callback_score(baseline, targets, samples)
    after, new_extras = callback_score(candidate, targets, samples)
    return dict(gained=sorted(after.keys() - before.keys()), lost=sorted(before.keys() - after.keys()),
                extras_equal=old_extras == new_extras,
                shifts=[dict(index=i, word=targets[i][0], before=before[i], after=after[i],
                             delta_ms=(after[i]-before[i])/16)
                        for i in sorted(before.keys() & after.keys()) if before[i] != after[i]])


def paired_callbacks(callbacks, reference, targets, samples):
    candidate, extra = callback_score(callbacks, targets, samples)
    vendor, other = callback_score(reference, targets, samples)
    by_word = {}
    for word in (1, 2):
        indices = {i for i, (label, _, _) in enumerate(targets) if label == word}
        common = sorted(indices & candidate.keys() & vendor.keys())
        by_word[word] = dict(both=len(common), neither=len(indices - candidate.keys() - vendor.keys()),
                             r1_only=len((indices & candidate.keys()) - vendor.keys()),
                             qivw_only=len((indices & vendor.keys()) - candidate.keys()),
                             r1_minus_qivw_ms=[(candidate[i] - vendor[i])/16 for i in common])
    return dict(by_word=by_word, r1_extra=extra, qivw_extra=other)


def probe_reviews(probes, reviews):
    lookup = {}
    for _, _, word, audio, verdict in reviews:
        key = (word, sha256(audio).digest())
        if lookup.setdefault(key, verdict) != verdict:
            raise ValueError("Conflicting probe reviews")
    labels = [lookup.get((word, sha256(audio).digest())) for word, audio in probes]
    if any(label not in ("accepted", "rejected") for label in labels):
        raise ValueError("Missing probe review")
    return labels


def delivery_report(callbacks, targets, samples, labels=None):
    hits, extras = callback_score(callbacks, targets, samples)
    output = dict(extras=extras, missed=[i for i in range(len(targets)) if i not in hits],
                  latest_from_clip_end_ms=max(((end-targets[i][2])/16 for i, end in hits.items()),
                                              default=None))
    if labels is not None:
        if len(labels) != len(targets):
            raise ValueError("Review count mismatch")
        groups = {}
        for i, (word, _, _) in enumerate(targets):
            row = groups.setdefault(f"K{word}/{labels[i]}", dict(total=0, matched=0))
            row["total"] += 1
            row["matched"] += i in hits
        output["reviews"] = groups
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--candidate", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--plan", action="store_true", help="Emit two feed-only QIVW stream identities")
    mode.add_argument("--reference", type=Path, help="Import completed independent QIVW v3 JSONL")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--feed-only", action="store_true", help="Measure callbacks without flushing at EOF")
    parser.add_argument("--xiao-sdk", action="store_true",
                        help="Report V vs enhanced SDK callback differences without requiring debug peaks or equality")
    parser.add_argument("--reviews", action="store_true", help="Group feed-only probes by machine ASR verdict")
    parser.add_argument("--windows", action="store_true", help="Only compare reset controls on the candidate")
    args = parser.parse_args()
    if args.xiao_sdk and (args.plan or args.windows):
        parser.error("SDK comparison needs two feed-only replays")
    if args.plan or args.reference or args.reviews or args.xiao_sdk:
        args.feed_only = True
    if args.feed_only and args.windows:
        parser.error("Reset windows use finite replay")
    paths = []
    if not args.plan and not (args.reference and args.dry_run):
        if not args.baseline or not args.candidate:
            parser.error("Need both --baseline and --candidate")
        paths = [args.baseline.resolve(), args.candidate.resolve()]
    hashes = [sha256(path.read_bytes()).hexdigest() for path in paths]
    if paths and hashes[0] == hashes[1]:
        parser.error("Need distinct binaries")
    groups, pcm = load(args.root / "himia-hardneg-20260928")
    negatives = [pcm[name] for names in groups.values() for name in names]
    probes = [(k, data) for k, data in development_clips(args.root) if k]
    labels = None
    if args.reviews:
        if __package__:
            from .pcr02_r1_paths import reviewed
        else:
            from pcr02_r1_paths import reviewed
        labels = probe_reviews(probes, reviewed(args.root))
    report = dict(binaries=hashes, negatives=len(negatives), speakers=len(groups))
    if args.xiao_sdk:
        report["comparison"] = "v-xiao-sdk-delivery-only"
    streams = {}
    for name, cases in (("negative", []), ("mixed", probes)):
        data, targets = assemble(negatives, cases)
        streams[name] = data, targets
        report[name] = dict(pcm=sha256(data).hexdigest(), samples=len(data)//2,
                            targets=[sum(k == w for k, _ in cases) for w in (1, 2)])
    lengths = {report[name]["pcm"]: report[name]["samples"] for name in streams}
    if len(lengths) != 2 or not probes:
        raise ValueError("Missing distinct mixed stream")
    if args.plan:
        for key, samples in lengths.items():
            print(json.dumps(field.delivery_identity(key, samples, True), sort_keys=True))
        return
    if args.reference:
        with args.reference.open(encoding="utf-8") as lines:
            ids, ends = field.delivery_reference(lines, lengths, True)
        report["reference_streams"] = len(ids)
    with ThreadPoolExecutor(max_workers=4) as pool:
        jobs = {}
        for name, (data, targets) in streams.items():
            if args.windows and targets and not args.dry_run:
                report["controls"] = windows(paths[1], data, targets)
            elif not args.dry_run and not args.windows:
                options = [{"sdk_identity": pair} for pair in sdk_models()] if args.xiao_sdk else [{}, {}]
                jobs[name] = [pool.submit(run, path, data, targets, feed_only=args.feed_only, **opts)
                              for path, opts in zip(paths, options)]
        for name, pair in jobs.items():
            a, b = [job.result() for job in pair]
            keys = [] if args.xiao_sdk else ["identity", "event_sha256", "bounds_sha256"]
            if args.feed_only:
                keys.append("callbacks")
                report[name]["callback_changes"] = callback_changes(
                    a["callbacks"], b["callbacks"], streams[name][1], report[name]["samples"])
                for row in (a, b):
                    row["delivery"] = delivery_report(row["callbacks"], streams[name][1],
                                                      report[name]["samples"], labels if name == "mixed" else None)
            if args.reference:
                key = report[name]["pcm"]
                vendor = list(zip(ids[key], ends[key]))
                report[name]["qivw_delivery"] = delivery_report(
                    vendor, streams[name][1], lengths[key], labels if name == "mixed" else None)
                for row in (a, b):
                    row["paired"] = paired_callbacks(row["callbacks"], vendor, streams[name][1], lengths[key])
            differences = [key for key in keys if a[key] != b[key]]
            report[name].update(baseline=a, candidate=b, equal=not differences, differences=differences)
    if args.feed_only:
        report["feed_only"] = True
    if hashes != [sha256(path.read_bytes()).hexdigest() for path in paths]:
        raise ValueError("Replay changed")
    print(json.dumps(report, sort_keys=True))
    if not args.xiao_sdk and any(not report[name]["equal"] for name in jobs):
        raise SystemExit("Replay mismatch")


if __name__ == "__main__":
    main()
