"""Check compiled temporal output and new playback phases before a board trial."""
import argparse
import ctypes
from pathlib import Path
import numpy as np
from tools.codex_assets.iford_adapt52 import BUILD, REF, HEADS, replay, dominates, torch
from tools.codex_assets.iford_export52 import validate
from tools.codex_assets.iford_temporal45 import predict


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root",type=Path,required=True)
    p.add_argument("--dry-run",action="store_true")
    a = p.parse_args()
    torch.set_num_threads(1)
    model = validate(a.root)
    lib = ctypes.CDLL(str((a.root/"temporal52.so").resolve())).scores52
    ptr = np.ctypeslib.ndpointer(dtype="f4",flags="C_CONTIGUOUS")
    lib.argtypes = [ctypes.c_uint,ptr,ptr,ptr]
    lib.restype = None
    paths = sorted(REF.glob("*.npz")) + [REF/"hold/transfer-3.npz"]
    paths += sorted((BUILD/"iford-gate50").glob("*-1.npz"))
    extra = [a.root/"hold"/f"{n}-{s}.npz" for n in ("clean","overlap","background") for s in (3,5)]
    if len(paths)!=36:
        raise ValueError("missing base traces")
    peak, chunks, changed = 0.,0,0
    for path in paths+extra:
        with np.load(path) as d:
            q,h = (np.ascontiguousarray(d[k],dtype="f4") for k in ("q","h"))
        if q.shape!=(len(h),10,5) or h.shape!=(len(q),512):
            raise ValueError("bad input dimensions")
        out = np.zeros((len(q),2),dtype="f4")
        lib(len(q),h,q,out)
        ref = predict(model,q,h)
        np.testing.assert_allclose(out,ref,atol=2e-5)
        np.testing.assert_array_equal(out>=.999,ref>=.999)
        peak = max(peak,float(abs(out-ref).max()))
        chunks += len(q)
        if path in extra:
            base,old = replay(path,{},None,return_hits=True)
            new,hits = replay(path,{},None,return_hits=True,head_overrides={HEADS[2]:model})
            print(path.stem,base,new,len(old-hits))
            if old-hits or not dominates(new,base):
                raise ValueError("new playback regression")
            changed += len(hits-old)
    print("streams/chunks/max_diff/new_hits",len(paths+extra),chunks,peak,changed)


if __name__=="__main__":
    main()
