"""Build the host replay variants without overwriting prior outputs."""
import argparse
from hashlib import sha256
from pathlib import Path
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parents[2]
BUILD = ROOT/"build"


def recipes(root):
    for key in ("old","dual","restore","control","feedback","teacher",
                "control55","feedback55","teacher55","old_scan","dual_scan",
                "old_cal","dual_cal","teacher_cal"):
        flags = []
        if not key.startswith("old"):
            flags.append("-DIFORD_GATE55")
            if not (key.startswith("dual") or key.endswith("55")):
                flags.append("-DIFORD_GATE56")
        if key.endswith("_scan"):
            flags.append("-DIFORD_SCAN56_ABLATION")
        if key.endswith("_cal"):
            flags += ["-DIFORD_SCAN56_CALIBRATED","-I"+str(root)]
        head = key.split("_")[0].replace("55","")
        weights = root/head if head in ("control","feedback","teacher") else BUILD/"iford-heads41"
        includes = [weights,BUILD/"iford-gate49/b",BUILD/"iford-gate46",BUILD/"iford-gate45",
                    BUILD/"iford-gate43"]
        yield key,["cc","-O2","-std=c11","-Wall","-Wextra","-Werror","-fPIC","-shared",
                   *["-I"+str(d) for d in includes],*flags,str(ROOT/"tests/iford_stream56.c"),"-lm"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    args = p.parse_args()
    for key,command in recipes(args.root.resolve()):
        dest = args.root/(key+".so")
        if args.dry_run:
            print(*command,"-o",dest)
            continue
        with tempfile.TemporaryDirectory(dir=args.root) as tmp:
            lib = Path(tmp)/dest.name
            subprocess.run([*command,"-o",str(lib)],check=True)
            with dest.open("xb") as f:
                f.write(lib.read_bytes())
        print(key,sha256(dest.read_bytes()).hexdigest())


if __name__=="__main__":
    main()
