"""Verify isolated GNU ld maps against the installed R1 archives and original ARM programs."""
import argparse
from hashlib import sha256
import json
import mmap
from pathlib import Path
import re
import struct
import subprocess

if __package__:
    from .pcr02_link_audit import PROGRAMS
else:
    from pcr02_link_audit import PROGRAMS

MEMBERS = {
    "pcr02_r1.c.o": "pcr02_feed",
    "r1d_pcm.c.o": "r1d_pcm_feed",
    "reference64_fbank.c.o": "r1d_fbank_fbank_frame",
    "sha256.c.o": "r1d_sha256_memory_hex",
    "pcr02_network.c.o": "pcr02_step",
    "pcr02_stream.c.o": "pcr02_r1d_create_view",
    "pcr02_sdk.c.o": "fsmn_sdk_feed",
    "i16_certified_head.c.o": "r1_i16_step",
    "r1_policy.c.o": "fsmn_detector_step",
}
VENDOR = re.compile(r"aiawaken|libmsc\.|qivw\.h|msp_(?:types|cmn|errors)\.h", re.I)


def digest(path):
    h = sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1048576), b""):
            h.update(block)
    return h.hexdigest()


def text_ranges(lines, sources, *, compact_mel=False):
    found = {}
    for line in lines:
        if compact_mel and ("reference64_fbank.c.o" in line or "r1d_fbank_fbank_frame" in line):
            raise ValueError("Unexpected dense frontend linked with compact mel")
        if VENDOR.search(line):
            raise ValueError("Vendor input in link map")
        fields = line.split()
        if len(fields) != 4 or fields[0] != ".text" or fields[3] not in sources:
            continue
        name = sources[fields[3]]
        start, size = int(fields[1], 16), int(fields[2], 16)
        if name in found or start <= 0 or size <= 0:
            raise ValueError("Duplicate or empty linked text section")
        found[name] = start, start + size
    if set(found) != set(sources.values()):
        raise ValueError("Missing archive contributions: " + str(sorted(set(sources.values()) - set(found))))
    return found


def verify_symbols(lines, ranges):
    seen = set()
    for line in lines:
        fields = line.split()
        if len(fields) != 4 or fields[2] != "T" or fields[3] not in ranges:
            continue
        name = fields[3]
        address, length = int(fields[0], 16) & ~1, int(fields[1], 16)
        start, end = ranges[name]
        if name in seen or length <= 0 or not start <= address < address + length <= end:
            raise ValueError("Symbol outside expected archive member: " + name)
        seen.add(name)
    if seen != set(ranges):
        raise ValueError("Missing linked symbols")


def member_text(obj, *, pending_sdk=False):
    """Read the single .text and its ARM REL entries from an ELF32 object."""
    if (len(obj) < 52 or obj[:7] != b"\x7fELF\x01\x01\x01" or
            struct.unpack_from("<HH", obj, 16) != (1, 40)):
        raise ValueError("Expected relocatable ARM object")
    offset, = struct.unpack_from("<I", obj, 32)
    width, count, strings = struct.unpack_from("<HHH", obj, 46)
    if width != 40 or strings >= count or offset + count*width > len(obj):
        raise ValueError("Invalid section table")
    sections = [struct.unpack_from("<10I", obj, offset + i*width) for i in range(count)]

    def contents(section):
        start, size = section[4:6]
        if start + size > len(obj):
            raise ValueError("Truncated object section")
        return obj[start:start+size]

    names = contents(sections[strings])
    index, = (i for i, s in enumerate(sections) if names[s[0]:s[0]+6] == b".text\0")
    code = contents(sections[index])
    if not code or sections[index][1] != 1 or sections[index][2] & 6 != 6:
        raise ValueError("Expected executable text")
    ignore = set()
    got = []
    for section in sections:
        if section[1] not in (4, 9) or section[7] != index:
            continue
        if section[1] != 9 or section[9] != 8 or section[5] % 8:
            raise ValueError("Expected ELF32 REL entries")
        for pos, info in struct.iter_unpack("<II", contents(section)):
            # R_ARM_REL32, R_ARM_THM_CALL, R_ARM_THM_JUMP24 each occupy four bytes.
            kind = info & 255
            if pos % 2 or pos + 4 > len(code):
                raise ValueError("Unsupported text relocation")
            if pending_sdk and kind in (25, 26):
                # GCC 11 ARM PIC takes the address of the partial-repeat check.
                if pos % 4 or section[6] >= count:
                    raise ValueError("Invalid GOT reference")
                symbols = sections[section[6]]
                if (symbols[1] != 2 or symbols[9] != 16 or symbols[5] % 16 or
                        symbols[6] >= count or sections[symbols[6]][1] != 3 or
                        info >> 8 >= symbols[5] // 16):
                    raise ValueError("Invalid symbol table")
                name, value, size, flags, visibility, shndx = struct.unpack_from(
                    "<IIIBBH", contents(symbols), (info >> 8) * 16)
                strings_data = contents(sections[symbols[6]])
                expected = b"_GLOBAL_OFFSET_TABLE_\0" if kind == 25 else b"pcr02_partial\0"
                if ((value, size, flags, visibility, shndx) != (0, 0, 16, 0, 0) or
                        not strings_data.startswith(expected, name)):
                    raise ValueError("Unexpected pending SDK relocation symbol")
                got.append(kind)
            elif kind not in (3, 10, 30):
                raise ValueError("Unsupported text relocation")
            region = set(range(pos, pos + 4))
            if region & ignore:
                raise ValueError("Overlapping text relocations")
            ignore.update(region)
    if pending_sdk and sorted(got) != [25, 26, 26]:
        raise ValueError("Unexpected pending SDK GOT layout")
    if len(ignore) >= len(code):
        raise ValueError("No comparable code")
    return code, ignore


def check_code(image, ranges, objects):
    if image[:7] != b"\x7fELF\x01\x01\x01" or struct.unpack_from("<H", image, 18)[0] != 40:
        raise ValueError("Expected ARM image")
    offset, = struct.unpack_from("<I", image, 28)
    size, count = struct.unpack_from("<HH", image, 42)
    if size != 32 or offset + count * size > len(image):
        raise ValueError("Invalid segment table")
    segments = [struct.unpack_from("<8I", image, offset + i*size) for i in range(count)]
    checked = excluded = 0
    for symbol, (start, end) in ranges.items():
        code, ignore = objects[symbol]
        pos, = (file_offset + start - va for tag, file_offset, va, _, length, _, flags, _ in segments
                if tag == 1 and flags == 5 and va <= start < end <= va + length)
        actual = image[pos:pos + end-start]
        if len(actual) != len(code) or any(a != b and i not in ignore
                                           for i, (a, b) in enumerate(zip(actual, code))):
            raise ValueError("Unexpected linked text: " + symbol)
        checked += len(code) - len(ignore)
        excluded += len(ignore)
    return dict(checked_bytes=checked, relocation_bytes=excluded)


CONSUMERS = {
    "libai.a": "modules/ai/wakeup_test/chenyf/wakeup_test.user.arm.d",
    "libapp.a": "modules/app/src/app_diag/provider/app_diag_ai_provider.user.arm.d",
}


def check_import(lines, sdk, archive, member):
    """Read the archive extraction reason, before any discarded sections."""
    target = str(sdk / "lib/libpcr02_wake.a") + "(pcr02_r1.c.o)"
    caller = str(archive) + "(" + member + ")"
    lines = iter(lines)
    for line in lines:
        if line.strip() == "Discarded input sections":
            break
        if line.strip() == target:
            fields = next(lines, "").split()
            if len(fields) != 2 or str(Path(fields[0])) != caller or fields[1] != "(pcr02_open)":
                raise ValueError("Unexpected caller of the wakeup archive")
            return
    raise ValueError("Missing wakeup archive extraction reason")


def consumer_evidence(root, sdk, prefix, program):
    lib = "libai.a" if program == "prog_pcr02" else "libapp.a"
    dep = root / CONSUMERS[lib]
    obj = dep.with_suffix(".o")
    archive = root / "libs/arm/libs/glibc/11.1.0/static" / lib
    if not dep.read_text().startswith(str(obj) + ":") or not obj.is_file():
        raise ValueError("Consumer dependency target mismatch")
    with (root / "r1-link-check" / (program + ".map")).open(errors="replace") as lines:
        check_import(lines, sdk, archive, obj.name)
    names = subprocess.check_output([prefix+"ar", "t", archive], text=True, timeout=30)
    if names.splitlines().count(obj.name) != 1:
        raise ValueError("Missing or duplicate consumer member")
    data = subprocess.check_output([prefix+"ar", "p", archive, obj.name], timeout=30)
    if not data or data != obj.read_bytes():
        raise ValueError("Consumer archive differs from build object")
    refs = subprocess.check_output([prefix+"nm", "-u", obj], text=True, timeout=30)
    imports = {s.split()[1] for s in refs.splitlines() if s.split()[:1] == ["U"] and len(s.split()) == 2}
    if not {"pcr02_open", "pcr02_feed", "pcr02_reset", "pcr02_close"} <= imports:
        raise ValueError("Missing native consumer references")
    return dict(archive=lib, member=obj.name, sha256=sha256(data).hexdigest())


def dependencies(root, sdk):
    header = str(sdk / "include/pcr02_wake.h")
    consumers = set()
    files = list(root.rglob("*.user.arm.d"))
    for dep in files:
        contents = dep.read_text()
        if VENDOR.search(contents):
            raise ValueError("Unexpected vendor header dependency")
        for item in contents.split():
            if item.endswith("/pcr02_wake.h") or item == "pcr02_wake.h":
                if item != header:
                    raise ValueError("Wrong SDK header")
                consumers.add(str(dep.relative_to(root)))
    expected = set(CONSUMERS.values())
    if not expected <= consumers:
        raise ValueError("Missing native consumer dependency")
    return dict(dependencies=len(files), consumers=sorted(consumers))


def relink_digest(path, original, expected=None):
    fingerprint = digest(path)
    if path.samefile(original) or fingerprint != digest(original):
        raise ValueError("Relink differs or is not independent: " + path.name)
    if expected is not None and fingerprint != expected:
        raise ValueError("Replay differs from validated build")
    return fingerprint


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--sdk", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--compact-mel", action="store_true",
                        help="Require compact frontend and reject dense frontend linkage")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--pending-sdk", action="store_true",
                        help="Require the GCC 11 ARM pending callback GOT layout in pcr02_sdk.c.o")
    parser.add_argument("--replay-link", type=Path,
                        help="Independent replay relink with adjacent <filename>.map")
    parser.add_argument("--replay-sha256", help="Digest of the previously tested replay")
    parser.add_argument("--adapter", type=Path,
                        help="Check native driver and its adjacent .map against the main AI archive")
    parser.add_argument("--verify-consumers", action="store_true",
                        help="Verify PCR02 business objects and GNU ld archive extraction reasons")
    args = parser.parse_args()
    if ((args.replay_link is None) != (args.replay_sha256 is None)
            or (args.replay_sha256 is not None and not re.fullmatch("[0-9a-f]{64}", args.replay_sha256))):
        parser.error("Pair --replay-link with a lowercase --replay-sha256")
    root, sdk = (p.resolve(strict=True) for p in (args.source, args.sdk))
    if (root / "libs/3rdparty/aiawaken").exists() or (root / ".git").exists():
        parser.error("Expected disposable build without vendor SDK")
    sources, hashes, objects = {}, {}, {}
    members = MEMBERS.copy()
    if args.compact_mel:
        members["pcr02_mel.c.o"] = "r1_mel_frame"
    for lib in ("libpcr02_wake.a", "libkws_pipeline.a"):
        archive = sdk / "lib" / lib
        hashes[lib] = digest(archive)
        names = subprocess.check_output([args.prefix + "ar", "t", archive], text=True, timeout=30).splitlines()
        expected = {m for m in members if (m == "pcr02_r1.c.o") == (lib == "libpcr02_wake.a")}
        if len(names) != len(expected) or set(names) != expected:
            raise ValueError("Unexpected archive layout")
        for name in names:
            if args.compact_mel and name == "reference64_fbank.c.o":
                continue  # Retained for direct SDK callers, never used by these applications.
            sources[f"{archive}({name})"] = members[name]
            obj = subprocess.check_output([args.prefix + "ar", "p", archive, name], timeout=30)
            objects[members[name]] = member_text(obj, pending_sdk=args.pending_sdk and name == "pcr02_sdk.c.o")
    report = dict(archives=hashes, **dependencies(root, sdk), audited=False)
    if not args.dry_run:
        check = root / "r1-link-check"
        programs = {}
        targets = [(name, check / name, root / "out/arm/app" / name, None) for name in PROGRAMS]
        if args.replay_link:
            targets.append(("pcr02_replay", args.replay_link, sdk / "bin/pcr02_replay",
                            args.replay_sha256))
        if args.adapter:
            targets.append(("adapter", args.adapter, None, None))
        for name, path, original, expected in targets:
            fingerprint = digest(path) if original is None else relink_digest(path, original, expected)
            with path.with_name(path.name + ".map").open(errors="replace") as f:
                if name == "adapter":
                    check_import(f, sdk, root / "libs/arm/libs/glibc/11.1.0/static/libai.a",
                                 Path(CONSUMERS["libai.a"]).with_suffix(".o").name)
                    f.seek(0)
                ranges = text_ranges(f, sources, compact_mel=args.compact_mel)
            symbols = subprocess.check_output([args.prefix + "nm", "-g", "-S", "--defined-only", path],
                                              timeout=90, text=True)
            verify_symbols(symbols.splitlines(), ranges)
            with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as image:
                stats = check_code(image, ranges, objects)
            record = dict(sha256=fingerprint, verified_members=len(ranges), **stats)
            if name in PROGRAMS:
                if args.verify_consumers:
                    record["consumer"] = consumer_evidence(root, sdk, args.prefix, name)
                programs[name] = record
            else:
                report["adapter" if name == "adapter" else "replay"] = record
        report.update(programs=programs, audited=True)
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
