"""Offline audit of unstripped PCR02 ARM research programs. Never executes them."""
import argparse
import hashlib
import json
import mmap
from pathlib import Path
import re
import struct
import subprocess

PROGRAMS = ("prog_pcr02", "prog_product_test", "prog_tool")
WEIGHTS = {
    "model.r1hq8": "63f18045c64f95e0a57776a2860a2714fdf3fd8f21472d59fe865608030f3ed4",
    "frontend.f32le": "49c42226c617fad81c5edb683a6332bdb82b52e37040f724eac23522a504db49",
}
REQUIRED = {"pcr02_open", "pcr02_feed", "pcr02_close", "pcr02_model_sha256", "fsmn_sdk_feed"}
VENDOR = (b"libmsc.so", b"QIVWAudioWrite", b"QIVWSessionBegin", b"QIVWSessionEnd",
          b"QIVWRegisterNotify", b"wakeupresource.jet")


def load_segments(data):
    if len(data) < 52 or data[:7] != b"\x7fELF\x01\x01\x01":
        raise ValueError("Expected ELF32 little endian")
    kind, machine = struct.unpack_from("<HH", data, 16)
    flags, = struct.unpack_from("<I", data, 36)
    if machine != 40 or kind not in (2, 3) or not flags & 0x400:
        raise ValueError("Expected ARM hard-float executable")
    offset, = struct.unpack_from("<I", data, 28)
    size, count = struct.unpack_from("<HH", data, 42)
    if size != 32 or not count or offset + count * size > len(data):
        raise ValueError("Invalid program headers")
    segments = []
    for i in range(count):
        tag, start, va, _, length, mem, perms, _ = struct.unpack_from("<8I", data, offset + i * size)
        if tag == 1:
            if length > mem or start + length > len(data):
                raise ValueError("Invalid load segment")
            if perms & 4 and not perms & 2:
                segments.append((start, start + length, va))
    if not segments:
        raise ValueError("Missing read-only segment")
    return segments


def protected_rows(rows, wo):
    if len(rows) != 1128 or len(wo) != 564:
        raise ValueError("Invalid K1 row layout")
    return rows[:560] + wo[:560] + rows[1120:1124] + wo[560:]


def terminal_row(package):
    if __package__:
        from . import pcr02_r1_suffix_pack as source
    else:
        import pcr02_r1_suffix_pack as source
    if hashlib.sha256(package).hexdigest() != source.PACK:
        raise ValueError("Unexpected terminal source")
    row = source.early.fit.project(package, bytes(2256))
    if hashlib.sha256(row).hexdigest() != source.ROW:
        raise ValueError("Unexpected terminal row")
    return row


def support_identity(event, data):
    if __package__:
        from .pcr02_r1_band_fit import MODEL, XIAO_SHA
    else:
        from pcr02_r1_band_fit import MODEL, XIAO_SHA
    if event != MODEL or hashlib.sha256(data).hexdigest() != XIAO_SHA:
        raise ValueError("Unexpected XIAO SDK input")
    return hashlib.sha256(f"pcr02-xiao-support3-v1:{event}:{XIAO_SHA}".encode()).hexdigest()


def payloads(weights, suffix_model=None, protected_wo=None, terminal_pack=None, xiao_sdk=None):
    if xiao_sdk is not None and terminal_pack is None:
        raise ValueError("XIAO SDK requires terminal WO")
    if terminal_pack is not None and protected_wo is None:
        raise ValueError("Terminal WO requires protected WO")
    if protected_wo is not None and suffix_model is None:
        raise ValueError("Protected WO requires the tempo suffix model")
    blobs = {name: (weights / name).read_bytes() for name in WEIGHTS}
    if any(hashlib.sha256(blob).hexdigest() != WEIGHTS[name] for name, blob in blobs.items()):
        raise ValueError("Unexpected research model or frontend")
    if suffix_model is not None:
        if __package__:
            from .pcr02_r1_fold import FOLDED
        else:
            from pcr02_r1_fold import FOLDED
        base = blobs.pop("model.r1hq8")
        blobs["varied.r1hq8"] = suffix_model.read_bytes()
        expected = FOLDED
        if protected_wo is not None:
            if __package__:
                from . import pcr02_r1_protected_row as protected
            else:
                import pcr02_r1_protected_row as protected
            expected = protected.early.pack.PACK
            wo = protected_wo.read_bytes()
            guard = hashlib.sha256(wo).hexdigest()
            event = protected.identity(guard)
            if terminal_pack is not None:
                if guard != protected.PHASE_GUARD:
                    raise ValueError("Terminal WO requires phase guard")
                package = terminal_pack.read_bytes()
                blobs["terminal_row"] = terminal_row(package)
                source_id = hashlib.sha256(package).hexdigest()
                event = hashlib.sha256(f"pcr02-terminal-v1:{event}:{source_id}".encode()).hexdigest()
                if xiao_sdk is not None:
                    blobs["xiao_sdk"] = xiao_sdk.read_bytes()
                    event = support_identity(event, blobs["xiao_sdk"])
            blobs["event_digest"] = event.encode("ascii") + b"\0"
        if hashlib.sha256(blobs["varied.r1hq8"]).hexdigest() != expected:
            raise ValueError("Unexpected varied package")
        biases = len(base) - 5*140*4 - 2601*4
        rows = base[-1120:] + b"".join(base[biases+4*i:biases+4*i+4] for i in (1462, 2093))
        if hashlib.sha256(rows).hexdigest() != "f1be4df335a6a8c39f0da0362523c1f6bd9d41783b523d15a36006966e51b2fb":
            raise ValueError("Unexpected K1 rows")
        blobs["k1_rows"] = rows if protected_wo is None else protected_rows(rows, wo)
    return blobs


def locate(data, blob, segments, *, name=None):
    pos = data.find(blob)
    if pos < 0 or data.find(blob, pos + 1) >= 0:
        raise ValueError("Expected exactly one matching payload")
    align = {"k1_rows": 4, "terminal_row": 4, "event_digest": 1}.get(name, 16)
    if not any(start <= pos and pos + len(blob) <= end and (va + pos - start) % align == 0
               for start, end, va in segments):
        raise ValueError("Payload outside aligned read-only load segment")
    return pos


def inspect(path, blobs, prefix):
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        segments = load_segments(data)
        if any(data.find(marker) >= 0 for marker in VENDOR):
            raise ValueError("Unexpected vendor marker in " + path.name)
        offsets = {name: locate(data, blob, segments, name=name) for name, blob in blobs.items()}
        digest = hashlib.sha256(data).hexdigest()
    names = subprocess.check_output([prefix + "nm", "-g", "--defined-only", str(path)],
                                    timeout=90).splitlines()
    symbols = {line.split()[-1] for line in names if b" T " in line}
    if "k1_rows" in blobs and b"pcr02_select_original" not in symbols:
        raise ValueError("Missing K1 row selector")
    if not all(name.encode() in symbols for name in REQUIRED):
        raise ValueError("Missing native text symbols in " + path.name)
    info = subprocess.check_output([prefix + "readelf", "-W", "-d", "-n", str(path)], timeout=30)
    ids = re.findall(rb"Build ID: ([0-9a-f]+)", info)
    if len(ids) != 1 or b"(NEEDED)" not in info or b"libmsc" in info:
        raise ValueError("Unexpected dynamic dependencies or BuildID")
    return dict(program=path.name, sha256=digest, build_id=ids[0].decode(), offsets=offsets)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bin", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--suffix-model", type=Path, help="Require a separate suffix package and K1 rows")
    parser.add_argument("--protected-wo", type=Path, help="Require tempo pack, protected WO and event digest")
    parser.add_argument("--terminal-pack", type=Path, help="Require the conditional K2 row and its event digest")
    parser.add_argument("--xiao-sdk", type=Path, help="Require selective XIAO weights and event digest")
    parser.add_argument("--prefix", required=True, help="Cross toolchain executable prefix")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    blobs = payloads(args.weights, args.suffix_model, args.protected_wo, args.terminal_pack, args.xiao_sdk)
    files = [(args.bin / name).resolve(strict=True) for name in PROGRAMS]
    if len(set(files)) != 3 or any(not p.is_file() for p in files):
        parser.error("Three distinct program files required")
    if args.dry_run:
        print(json.dumps(dict(inputs=len(files), audited=False)))
        return
    rows = [inspect(path, blobs, args.prefix) for path in files]
    if len({row["sha256"] for row in rows}) != 3:
        raise ValueError("Duplicated program bytes")
    hashes = {name: hashlib.sha256(blob).hexdigest() for name, blob in blobs.items()}
    print(json.dumps(dict(programs=rows, weights=hashes), sort_keys=True))


if __name__ == "__main__":
    main()
