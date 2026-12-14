"""Check a disposable PCR02 ARM stage against unstripped R1 inputs, without executing target code."""
import argparse
import hashlib
import json
import mmap
from pathlib import Path
import re
import subprocess
import tempfile

if __package__:
    from . import pcr02_link_audit as audit
else:
    import pcr02_link_audit as audit


def symbols(lines):
    imports, exports = set(), set()
    for line in lines:
        parts = line.split()
        if len(parts) < 8 or not parts[0].endswith(b":") or not parts[0][:-1].isdigit():
            continue
        bind, visibility, index, name = parts[4:8]
        if index == b"UND":
            if bind == b"GLOBAL":
                imports.add(name)
        elif bind in (b"GLOBAL", b"WEAK", b"UNIQUE") and visibility in (b"DEFAULT", b"PROTECTED"):
            exports.add(name.replace(b"@@", b"@"))
            if b"@@" in name:
                exports.add(name.split(b"@@")[0])
    return imports, exports


def resolve(name, directories):
    if not name or "/" in name or name in (".", ".."):
        raise ValueError("Expected a library basename")
    for root in directories:
        candidate = root / name
        if candidate.exists() or candidate.is_symlink():
            path = candidate.resolve(strict=True)
            if path.parent != root or not path.is_file():
                raise ValueError("Unexpected dependency path for " + name)
            return path
    raise ValueError("Missing library " + name)


def metadata(path, prefix):
    with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
        audit.load_segments(data)
        if any(data.find(marker) >= 0 for marker in audit.VENDOR):
            raise ValueError("Vendor wakeup marker in " + path.name)
        digest = hashlib.sha256(data).hexdigest()
    info = subprocess.check_output([prefix + "readelf", "-W", "-d", "-l", "--dyn-syms", str(path)],
                                   timeout=60)
    if b".dynsym" not in info:
        raise ValueError("Missing dynamic symbols in " + path.name)
    external = any(re.findall(rb"\((?:RPATH|RUNPATH)\).*?\[(.*?)\]", info))
    deps = re.findall(rb"\(NEEDED\).*?\[(.*?)\]", info)
    interpreter = re.findall(rb"Requesting program interpreter: (.*?)\]", info)
    if interpreter and interpreter != [b"/lib/ld-linux-armhf.so.3"]:
        raise ValueError("Unexpected interpreter")
    required, provided = symbols(info.splitlines())
    return digest, [s.decode("ascii") for s in deps], required, provided, bool(interpreter), external


def closure(exe, dirs, prefix, cache):
    pending, seen = [exe], set()
    required, provided = set(), set()
    while pending:
        path = pending.pop()
        if path in seen:
            continue
        seen.add(path)
        if path not in cache:
            cache[path] = metadata(path, prefix)
        _, deps, needs, defs, interpreter, _ = cache[path]
        if path == exe and not interpreter:
            raise ValueError("Missing ARM program interpreter")
        if interpreter:
            pending.append(resolve("ld-linux-armhf.so.3", dirs[1:]))
        pending.extend(resolve(name, dirs) for name in deps)
        required.update(needs)
        provided.update(defs)
    missing = required - provided
    if missing:
        raise ValueError(f"{exe.name}: {len(missing)} unmatched symbols, first {sorted(missing)[0][:100]!r}")
    return dict(libraries=len(seen) - 1, required_symbols=len(required))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("stage", "bin", "weights", "system-lib"):
        parser.add_argument("--" + arg, required=True, type=Path)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--suffix-model", type=Path, help="Require a separate suffix package and K1 rows")
    parser.add_argument("--protected-wo", type=Path, help="Require tempo pack, protected WO and event digest")
    parser.add_argument("--terminal-pack", type=Path, help="Require the conditional K2 row and its event digest")
    parser.add_argument("--xiao-sdk", type=Path, help="Require selective XIAO weights and event digest")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    stage = args.stage.resolve(strict=True)
    dirs = [(stage / "lib").resolve(strict=True), args.system_lib.resolve(strict=True)]
    if dirs[0].parent != stage or dirs[0] == dirs[1] or (stage / "bin").is_symlink():
        parser.error("Expected separate application and system directories")
    for path in stage.rglob("*"):
        if path.name in {"ivw", "_msc.cfg", "wakeupresource.jet"} or path.name.startswith("libmsc.so"):
            parser.error("Vendor wakeup remnant in stage")
        if path.is_symlink() and (stage not in path.resolve(strict=True).parents or path.is_dir()):
            parser.error("Unexpected staged link")
        if path.is_file() and not path.is_symlink() and path.stat().st_size:
            with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
                if any(data.find(marker) >= 0 for marker in (*audit.VENDOR, b"QIVW")):
                    parser.error("Vendor wakeup marker in staged files")
    blobs = audit.payloads(args.weights, args.suffix_model, args.protected_wo, args.terminal_pack, args.xiao_sdk)
    programs = [resolve(name, [stage / "bin"]) for name in audit.PROGRAMS]
    if any(path.name != name for path, name in zip(programs, audit.PROGRAMS)):
        parser.error("Unexpected program alias")
    if args.dry_run:
        print(json.dumps(dict(inputs=len(programs), audited=False)))
        return
    cache, rows = {}, []
    with tempfile.TemporaryDirectory() as temp:
        for source_name, path in zip(audit.PROGRAMS, programs):
            source = (args.bin / source_name).resolve(strict=True)
            identity = audit.inspect(source, blobs, args.prefix)
            expected = Path(temp) / source_name
            subprocess.run([args.prefix + "strip", "-s", "-o", str(expected), str(source)],
                           check=True, timeout=90)
            if expected.read_bytes() != path.read_bytes():
                raise ValueError("Installed program differs from stripped input: " + source_name)
            with path.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as data:
                segments = audit.load_segments(data)
                for key, blob in blobs.items():
                    audit.locate(data, blob, segments, name=key)
            counts = closure(path, dirs, args.prefix, cache)
            rows.append(dict(program=source_name, build_id=identity["build_id"],
                             sha256=cache[path][0], **counts))
    if len({row["sha256"] for row in rows}) != len(audit.PROGRAMS):
        raise ValueError("Duplicate staged programs")
    libraries = sorted((i, p.name, cache[p][0]) for i, root in enumerate(dirs)
                       for p in cache if p.parent == root)
    external = sorted(p.name for p in cache if cache[p][-1])
    print(json.dumps(dict(programs=rows, external_search_paths=external,
                          application_libs=sum(i == 0 for i, _, _ in libraries),
                          system_libs=sum(i == 1 for i, _, _ in libraries),
                          libraries_sha256=hashlib.sha256(json.dumps(libraries).encode()).hexdigest())))
    if external:
        raise SystemExit("Review nonempty ELF search paths before use")


if __name__ == "__main__":
    main()
