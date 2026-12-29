"""Historical evidence triage and small-panel sensitivity, never qualification."""
from collections import Counter
import hashlib
import json
import re
import math
import numpy as np
MARKERS={
"strict_zero":r"(零误触|无误触|全拒绝|误触归零|zero false|0 false|零假接受|零负例|负例全拒|严格拒绝|严格.*0/)",
"acoustic_truth":r"(发音真值|声学真值|独立观察|标签支持|音素证据|UNKNOWN|准入)",
"recall":r"(召回|漏唤|漏失|FRR|漏检|positive_hit|全串|完整.*[0-9]+/)",
"continuous":r"(连续负流|长流|持续流|negative.hours|FA/h|FAR|连续.*秒|负流|连续.*误触)",
"resource":r"(SSC305|ARM|C11|内存|算力|CPU|参数|RTF|资源)",
"training":r"(优化器|更新[0-9]|实际训练|实训|训练权重|真实训练|权重SHA)",
"threshold":r"(阈值|校准|工作点|threshold|calibration)",
"target":r"(目标隔离|隔离目标|两目标|Mero|Vosen|目标诊断|目标原音)",
"homophone":r"(同音词|同音风险|同音边界|同音对照|天然同音|marrow|Mary.merge|homophone|homophonic)"}
def digest(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,ensure_ascii=False,separators=(",",":"),allow_nan=False).encode()).hexdigest()
def screen_index(index):
    """Tags find relevant wording, not causal discard reasons or eligibility."""
    rows=index["records"];ids=[r["id"]for r in rows]
    if len(ids)!=len(set(ids)):raise ValueError("duplicate historical record")
    out=[];counts={k:Counter()for k in MARKERS}
    for r in rows:
        t=" ".join([r["title"],*r["observations"],r["next_step"]])
        tags=[k for k,p in MARKERS.items()if re.search(p,t,re.I)]
        out.append(dict(id=r["id"],scope=r["scope"],decision=r["decision"],record_sha256=digest(r),tags=tags))
        for k in tags:counts[k][r["decision"]]+=1
    return dict(scope="mechanical text triage, overlapping markers, not raw metric validation or evidence of causal rejection",
                count=len(rows),index_sha256=digest(index),scopes=dict(Counter(r["scope"]for r in rows)),
                decisions=dict(Counter(r["decision"]for r in rows)),markers={k:dict(v)for k,v in counts.items()},records=out,
                promotion_allowed=False)
def dev_clip_threshold(max_wrong_scores,budget):
    """Strict > threshold; one wrong score max per actual dev clip.
    Non-finite -inf means no eligible wrong winner. Ties not split.
    This is not a per-query false-positive rate nor a continuous FA/h gate."""
    a=np.asarray(max_wrong_scores,dtype=np.float64)
    if a.ndim!=1 or not len(a) or np.isnan(a).any() or np.isposinf(a).any() or not math.isfinite(budget) or not 0<=budget<1:
        raise ValueError("invalid dev clip scores/budget")
    k=math.floor(len(a)*budget)
    return float(np.sort(a)[::-1][k])
