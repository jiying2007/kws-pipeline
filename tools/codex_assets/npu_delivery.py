"""Build or check the internal PCR02 IFORD 1212 kit, using only stdlib."""
import argparse
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tarfile
import tempfile

ROOT = Path(__file__).resolve().parents[2]
IFORD = Path("integration/iford")
ASSETS = {
    "compact.img": ("build/npu-r4-s02-1212/compact.img",
                    "108f624c0d7ae9ab94eca2296aaeef1c17814f6f381f5b2775fce4de0d600d95"),
    "smoke.pcm5": ("build/npu-r5-pcm/smoke.pcm5",
                   "c6c1d27381d39369a017858be7a95d4597c4d37a771bcf58577c254721eda5a3"),
    "pair.pcm5": ("build/npu-r6-observer/pair.pcm5",
                  "b2d1888c43d3ed9591b7ed4d33da70e40f5daba9da7715c7f383e5a88636c87c"),
}
# R9 baseline, keyed by zero-based PCM5 stream number.
PAIR = {0: (1, 18000), 1: (2, 20880), 4: (1, 15120), 5: (2, 20240),
        7: (1, 11600), 8: (2, 18000), 13: (1, 18000), 14: (2, 20560),
        17: (1, 15440), 18: (2, 20240), 20: (1, 11600), 21: (2, 18000)}
SOURCES = [IFORD / name for name in (
    "iford_kws.c iford_kws.h observer.c observer.h observer_consumer.h "
    "pcm_ctc.h ipu_client.h replay_clock.h sdk_replay.c DELIVERY.md").split()]
SOURCES += list(map(Path, ("src/frontend.c", "src/frontend.h", "include/kws_pipeline/kws.h",
                           "tools/gen_parameter_limits.py", "configs/parameter-contract.json",
                           "tools/codex_assets/npu_delivery.py", "LICENSE", "THIRD_PARTY.md")))
FILES = sorted([*map(str, SOURCES), *ASSETS, "RIGHTS.md", "bin/iford-replay",
                "lib/libiford_kws.a", "include/iford_kws.h", "README.md"])


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def manifest(root):
    return "".join(f"{digest(root / name)}  {name}\n" for name in FILES)


def assets():
    for name, (rel, sha) in ASSETS.items():
        path = ROOT / name if (ROOT / "SHA256SUMS").exists() else ROOT / rel
        if digest(path) != sha:
            raise ValueError(f"identity mismatch: {name}")
        yield name, path


def verify():
    if manifest(ROOT).encode() != (ROOT / "SHA256SUMS").read_bytes():
        raise ValueError("kit manifest mismatch")
    list(assets())


def trace_check(path, case, paired=False, business40=False):
    if paired and business40:
        raise ValueError("conflicting packet modes")
    verify()
    data = (ROOT / (case + ".pcm5")).read_bytes()
    count = struct.unpack_from("<I", data, 4)[0]
    rows = iter(path.read_text(encoding="ascii").splitlines())

    def row(tag, size):
        fields = next(rows, "").split()
        if fields[:1] != [tag] or len(fields) != size + 1:
            raise ValueError(f"missing or misplaced {tag}")
        values = list(map(int, fields[1:]))
        if min(values) < 0:
            raise ValueError(f"invalid {tag}")
        return values

    if not row("T", 1)[0]:
        raise ValueError("epoch")
    offset, peak, packets, total = 8, 0, 0, 0
    costs = []
    blocks = 0
    expected = PAIR if case == "pair" else {}
    for index in range(count):
        length = struct.unpack_from("<I", data, offset)[0]
        offset += 4 + 2 * length
        total += length
        pos = frames = 0
        while pos < length:
            step = 640 if paired or business40 else 320
            pos = min(length, pos + step + (0 if pos or business40 else 80))
            available = max(0, (pos - 400) // 320 + 1)
            decoded = available if pos == length else available // 2 * 2
            if index in expected:
                word, end = expected[index]
                if frames <= (end - 400) // 320 < decoded:
                    if row("E", 3) != [index, word, end]:
                        raise ValueError(f"callback mismatch at stream {index}")
            i, sample, depth, frame, start, done, ipu, late = row("Q7", 8)
            if (i, sample, frame) != (index, pos, decoded) or not 1 <= depth <= 4:
                raise ValueError(f"packet mismatch at {index}/{pos}")
            if not late <= start <= start + ipu <= done <= 160_000_000:
                raise ValueError("invalid packet time")
            if decoded != frames:
                if not ipu:
                    raise ValueError("missing inference time")
                costs.append(done)
                # A fixed 40 ms EOF packet can run a pair and flush one frame.
                blocks += (decoded - frames + 1) // 2
            elif ipu:
                raise ValueError("unexpected inference")
            frames = decoded
            packets += 1
            peak = max(peak, depth)
    send, cpu = row("S", 2)
    if next(rows, None) is not None or not cpu or not send or offset != len(data):
        raise ValueError("incomplete or extra data")
    return dict(case=case, streams=count, callbacks=len(expected), packets=packets,
                blocks=blocks, inference_packets=len(costs),
                over_40ms=sum(x > 40000000 for x in costs),
                p99_ms=sorted(costs)[(99*len(costs)-1)//100]/1e6, max_ms=max(costs)/1e6,
                queue_peak=peak, max_push_us=send/1000, cpu_pct=round(cpu/total/625, 3),
                trace_sha256=digest(path))


def build(args):
    if (ROOT / "SHA256SUMS").exists():
        verify()
    project = args.project.resolve()
    inc = project / "release/include"
    lib = project / "image/output/miservice/config/lib"
    inputs = dict(assets())
    inputs.update({str(p): ROOT / p for p in SOURCES})
    inputs["RIGHTS.md"] = ROOT / ("RIGHTS.md" if (ROOT / "SHA256SUMS").exists()
                                  else "build/data-publish/kws-data-20260930/docs/RIGHTS.md")
    inputs["README.md"] = ROOT / IFORD / "DELIVERY.md"
    inputs["include/iford_kws.h"] = ROOT / IFORD / "iford_kws.h"
    for p in [*inputs.values(), inc / "ipu/iford/mi_ipu.h", lib / "libmi_ipu.so"]:
        if not p.is_file():
            raise ValueError(f"missing {p}")
    if args.dry_run:
        print("inputs OK", args.output)
        return
    args.output.mkdir(parents=True)
    kit = args.output.resolve() / "iford-1212"
    for name, path in inputs.items():
        dest = kit / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dest)
    (kit / "bin").mkdir()
    (kit / "lib").mkdir()
    with tempfile.TemporaryDirectory() as tmp:
        def run(*cmd):
            subprocess.run(cmd, cwd=kit, check=True)

        run(sys.executable, "-B", "tools/gen_parameter_limits.py",
            "configs/parameter-contract.json", tmp)
        cc = [args.cross + "gcc", "-std=c11", "-O2", "-Wall", "-Wextra", "-Werror",
              "-mcpu=cortex-a32", "-mfpu=neon-vfpv4", "-mfloat-abi=hard"]
        objects = []
        for src in [IFORD / "iford_kws.c", IFORD / "observer.c", Path("src/frontend.c")]:
            obj = Path(tmp) / (src.stem + ".o")
            run(*cc, "-isystem", inc, "-isystem", inc / "ipu/iford", "-Isrc",
                "-Iinclude", "-I" + tmp, "-c", src, "-o", obj)
            objects.append(obj)
        run(args.cross + "ar", "rcsD", "lib/libiford_kws.a", *objects)
        run(*cc, IFORD / "sdk_replay.c", "lib/libiford_kws.a", "-lm", "-L" + str(lib),
            "-Wl,-rpath-link," + str(lib), "-lmi_ipu", "-lmi_sys", "-Wl,--no-as-needed",
            "-lmi_common", "-lcam_fs_wrapper", "-lcam_os_wrapper", "-lpthread", "-ldl",
            "-lrt", "-o", "bin/iford-replay")
    (kit / "SHA256SUMS").write_text(manifest(kit))
    archive = kit.with_suffix(".tar.gz")
    with archive.open("xb") as f, gzip.GzipFile("", "wb", fileobj=f, mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for name in [*FILES, "SHA256SUMS"]:
                entry = tarfile.TarInfo("iford-1212/" + name)
                entry.size = (kit / name).stat().st_size
                entry.mode = 0o755 if name.startswith("bin/") else 0o644
                with (kit / name).open("rb") as src:
                    tar.addfile(entry, src)
    print(digest(archive), archive)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    b = sub.add_parser("build")
    b.add_argument("--project", required=True, type=Path)
    b.add_argument("--cross", required=True)
    b.add_argument("--output", required=True, type=Path)
    b.add_argument("--dry-run", action="store_true")
    sub.add_parser("verify")
    t = sub.add_parser("trace")
    t.add_argument("case", choices=["pair", "smoke"])
    t.add_argument("path", type=Path)
    mode = t.add_mutually_exclusive_group()
    mode.add_argument("--paired", action="store_true")
    mode.add_argument("--business40", action="store_true")
    args = ap.parse_args()
    if args.action == "build":
        build(args)
    elif args.action == "verify":
        verify()
        print("kit OK")
    else:
        print(json.dumps(trace_check(args.path, args.case, args.paired, args.business40),
                         sort_keys=True))


if __name__ == "__main__":
    main()
