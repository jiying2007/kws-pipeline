"""Prospective KWS acoustic/operational scoring. Numeric research readback only.

The sealed design is independently reviewed before any candidate replay. This
module checks its identity and accounting, not the truth of reviewer claims.
Historical G5 schemas and gates are deliberately untouched.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
from statistical_bounds import poisson_rate_upper, wilson_upper

KEYS = ("MERO", "VOSEN")
KINDS = {"TARGET", "EQUIVALENT", "NEAR_DISTINCT", "OTHER_WAKE", "OPEN", "UNKNOWN", "UNAVAILABLE"}
PLANNED = KINDS - {"UNKNOWN", "UNAVAILABLE"}
DESIGN = "english-kws-industry-eval-design-v1"
REPLAY = "english-kws-industry-eval-replay-v1"
RATE = 16000

def need(ok, msg):
    if not ok:
        raise ValueError(msg)

def sha(x):
    return isinstance(x, str) and len(x) == 64 and set(x) <= set("0123456789abcdef") and x != "0"*64

def raw_digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, ensure_ascii=False,
                                      separators=(",", ":"), allow_nan=False).encode()).hexdigest()

def exact_int(x, minimum=0):
    return type(x) is int and x >= minimum

def unique(rows, field):
    values = [r[field] for r in rows]
    need(all(isinstance(x,str) and x for x in values) and len(set(values)) == len(values), "duplicate or invalid "+field)
    return {r[field]: r for r in rows}

def rate(n, d, confidence=.95):
    return {"affected_trials": n, "trials": d, "rate": n/d if d else None,
            "wilson_upper_descriptive": wilson_upper(n,d,confidence) if d else None}

def event_list(x, samples):
    need(isinstance(x, list) and all(exact_int(e) and e <= samples for e in x)
         and x == sorted(set(x)), "invalid or duplicate event sample")
    return x

def percentile(x, q):
    if not x:
        return None
    return sorted(x)[math.ceil(q*len(x))-1]

def evaluate(design, replay):
    need(design.get("schema") == DESIGN and replay.get("schema") == REPLAY, "schema")
    need(replay.get("design_sha256") == raw_digest(design), "unfrozen design")
    need(design.get("scope") in ("synthetic_locked", "natural_locked"), "scope")
    need(all(sha(design.get(x))for x in ("annotation_review_sha256","split_review_sha256","corpus_manifest_sha256","calibration_lock_sha256")),
         "independently pinned annotation, split, corpus and calibration review required")
    scenes=design["scenes"]
    need(isinstance(scenes,list) and scenes and all(isinstance(x,str) and x for x in scenes)
         and len(scenes)==len(set(scenes)),"preregistered scenes required")
    packs = design["packs"]; points = design["working_points"]
    need(set(packs) == set(points) == set(KEYS) and all(sha(x) for x in (*packs.values(),*points.values()))
         and len(set(packs.values())) == 2 and len(set(points.values())) == 2, "independent pack and frozen point")
    need(replay.get("packs") == packs and replay.get("working_points") == points, "pack or working point drift")
    strata=design["near_strata"]
    need(set(strata)==set(KEYS) and all(isinstance(v,list) and v and all(isinstance(s,str) and s for s in v)
        and len(v)==len(set(v)) for v in strata.values()), "preregister distinct-phoneme challenge strata")
    clips = unique(design["clips"],"id"); streams=unique(design["streams"],"id")
    need(not set(clips)&set(streams), "clip/stream identity collision")
    need(set(replay["lanes"]) == set(KEYS), "two frozen lane replays required")
    identities=set()
    for r in clips.values():
        need(set(r["planned"]) == set(r["actual"]) == set(KEYS), "candidate-relative labels required")
        need(all(v in PLANNED for v in r["planned"].values()) and all(v in KINDS for v in r["actual"].values()), "invalid class")
        need(sum(v=="TARGET" for v in r["planned"].values()) <= 1, "two intended wakes for one isolated clip")
        need(sum(v in ("TARGET","EQUIVALENT") for v in r["actual"].values()) <= 1, "ambiguous cross-target acoustic identity")
        need(isinstance(r["family"],str) and r["family"] and isinstance(r["source"],str) and r["source"], "missing source/family")
        need(isinstance(r["stratum"],str) and r["stratum"] and r["scene"] in scenes, "missing stratum or scene")
        for k in KEYS:
            other=next(x for x in KEYS if x!=k)
            if r["planned"][k]=="NEAR_DISTINCT":need(r["stratum"] in strata[k],"unregistered challenge stratum")
            if r["actual"][k]=="OTHER_WAKE":need(r["actual"][other] in ("TARGET","EQUIVALENT"),"cross-wake lacks other acoustic support")
            if r["planned"][k]=="OTHER_WAKE":need(r["planned"][other] in ("TARGET","EQUIVALENT"),"cross-wake lacks other planned identity")
        if r["samples"] is None:
            need(r["pcm_sha256"] is None and r["actual"] == dict.fromkeys(KEYS,"UNAVAILABLE")
                 and r["word_end_sample"] is None, "failed generation cannot become a negative")
        else:
            need(exact_int(r["samples"],1) and sha(r["pcm_sha256"]) and sha(r["acoustic_review_sha256"])
                 and "UNAVAILABLE" not in r["actual"].values(), "missing reviewed PCM")
            need(r["pcm_sha256"] not in identities, "reused PCM")
            identities.add(r["pcm_sha256"])
            if any(v in ("TARGET","EQUIVALENT") for v in r["actual"].values()):
                need(exact_int(r["word_end_sample"]) and r["word_end_sample"] <= r["samples"], "missing word-end")
    for r in streams.values():
        need(exact_int(r["samples"],1) and sha(r["mother_sha256"]) and sha(r["negative_intent_review_sha256"])
             and r["mother_sha256"] not in identities, "invalid, duplicate or clip-overlapping stream")
        need(r["kind"] == ("natural_continuous" if design["scope"]=="natural_locked" else "synthetic_continuous"),
             "synthetic exposure cannot be substituted for natural exposure")
        need(isinstance(r["source_family"],str) and r["source_family"] and r["scene"] in scenes, "missing stream source family or scene")
        identities.add(r["mother_sha256"])
    hours=sum(r["samples"] for r in streams.values())/(RATE*3600)
    def stream_score(events, assessment, confidence):
        need(set(events)==set(streams), "missing stream replay")
        counts={i:len(event_list(v,streams[i]["samples"])) for i,v in events.items()}
        need(assessment.get("method") in ("independent_constant_rate","undetermined")
             and sha(assessment.get("review_sha256")), "rate model review required")
        n=sum(counts.values()); upper=poisson_rate_upper(n,hours,confidence) if hours and assessment["method"]=="independent_constant_rate" else None
        by_scene={}
        for scene in scenes:
            ids=[i for i,r in streams.items()if r["scene"]==scene]
            h=sum(streams[i]["samples"]for i in ids)/(RATE*3600);e=sum(counts[i]for i in ids)
            by_scene[scene]={"hours":h,"events":e,"fa_per_hour":e/h if h else None}
        return {"hours":hours,"events":n,"fa_per_hour":n/hours if hours else None,
                "session_count":len(streams),"by_scene":by_scene,
                "upper":upper,"confidence":confidence,"by_session":counts,
                "max_one_session":max(counts.values(),default=0),
                "point_exceeds_budget":bool(hours and n/hours>.1),
                "bound_met":bool(hours>=40 and len(streams)>=40 and upper is not None and upper<=.1)}
    results={}
    for k in KEYS:
        rec=replay["lanes"][k]; need(set(rec["clips"])==set(clips), "missing clip replay")
        planned=confirmed=hit=0; delays=[]; extra_events=0; equivalent=Counter(); open_stats=Counter()
        near=defaultdict(Counter); cross=Counter(); unknown=Counter(); mismatches=Counter(); families=defaultdict(Counter); scene_counts=defaultdict(Counter)
        for i,r in clips.items():
            plan,actual=r["planned"][k],r["actual"][k]; v=rec["clips"][i]
            if r["samples"] is None: need(v is None,"unavailable clip has events"); v=[]
            else: v=event_list(v,r["samples"])
            fired=bool(v)
            if plan!=actual:mismatches[plan+"->"+actual]+=1
            if plan=="TARGET":
                planned+=1;families[r["family"]]["planned"]+=1;scene_counts[r["scene"]]["planned"]+=1
                if actual in ("TARGET","EQUIVALENT"):
                    confirmed+=1;families[r["family"]]["confirmed"]+=1;scene_counts[r["scene"]]["confirmed"]+=1
                    matches=[e for e in v if r["word_end_sample"]-1600<=e<=r["word_end_sample"]+12000]
                    if matches:
                        hit+=1;families[r["family"]]["hits"]+=1;scene_counts[r["scene"]]["hits"]+=1;delays.append(matches[0]-r["word_end_sample"])
                    extra_events+=len(v)-int(bool(matches))
            if actual=="EQUIVALENT" and plan!="TARGET":
                equivalent.update(clips=1,triggered=int(fired),events=len(v))
            if actual in ("UNKNOWN","UNAVAILABLE"):
                unknown.update(clips=1,triggered=int(fired),events=len(v))
            if plan=="NEAR_DISTINCT":
                n=near[r["stratum"]];n["planned"]+=1
                if actual=="NEAR_DISTINCT": n.update(confirmed=1,triggered=int(fired),events=len(v))
            if plan=="OTHER_WAKE":
                cross["planned"]+=1
                if actual=="OTHER_WAKE":cross.update(confirmed=1,triggered=int(fired),events=len(v))
            if actual=="OPEN":open_stats.update(clips=1,triggered=int(fired),events=len(v))
        frr=rate(confirmed-hit,confirmed); near_stats={}
        for name,v in near.items():near_stats[name]={**dict(v),**rate(v["triggered"],v["confirmed"])}
        cross_stats={**dict(cross),**rate(cross["triggered"],cross["confirmed"])}
        # The historical synthetic G5 planned-target guard and 10% ceiling remain.
        # The natural study uses a separate 5% project objective, not an AVS claim.
        frr_budget=.05 if design["scope"]=="natural_locked" else .10
        target_ok=planned>=96 and confirmed>=math.ceil(23*planned/24) and hit>=math.ceil(.9*planned) and frr["rate"] is not None and frr["rate"]<=frr_budget
        # Existing G5 project operating points, not an industry-mandated per-clip FPR.
        # Retain separate support gate; missing/unknown cannot turn an empty group into a pass.
        challenge=lambda v:v.get("planned",0)>=96 and v.get("confirmed",0)>=math.ceil(.9*v["planned"]) and v["rate"] is not None and v["rate"]<=.05
        near_ok=set(near_stats)==set(strata[k]) and all(challenge(v)for v in near_stats.values())
        cross_ok=challenge(cross_stats)
        op=stream_score(rec["streams"],rec["rate_assessment"],.975)
        latency=percentile(delays,.95)
        results[k]={"planned":planned,"confirmed":confirmed,"hits":hit,"planned_recall":hit/planned if planned else None,
                    "frr_confirmed":frr,"frr_budget":frr_budget,"family_counts":dict(families),
                    "scene_counts":{s:{**dict(scene_counts[s]),"frr":rate(scene_counts[s]["confirmed"]-scene_counts[s]["hits"],scene_counts[s]["confirmed"]),
                                       "etsi_recommended_trial_floor":60,
                                       "confirmed_trial_floor_met":scene_counts[s]["confirmed"]>=60,
                                       "condition_qualification":"NOT_ESTABLISHED"}for s in scenes},
                    "equivalent_diagnostic":dict(equivalent),"near_distinct":near_stats,"other_wake":cross_stats,
                    "open_clip_diagnostic":dict(open_stats),"unknown_diagnostic":dict(unknown),"label_mismatches":dict(mismatches),
                    "extra_target_clip_events":extra_events,"p95_latency_samples":latency,"continuous_unintended":op,
                    "numeric_checks":{"target_support_and_recall":target_ok,"near_distinct":near_ok,"cross":cross_ok,
                                      "latency":latency is not None and latency<=8000,"continuous_40h_bound":op["bound_met"],
                                      "registered_scene_coverage":all(scene_counts[s]["confirmed"]>0 and op["by_scene"][s]["hours"]>0 for s in scenes)}}
    # Whole system after real arbitration: unique actual callbacks, not a summed lane count.
    sys_rec=replay.get("system")
    system=None
    if sys_rec is not None:
        need(sha(design.get("system_binding_sha256")) and sys_rec["binding_sha256"]==design["system_binding_sha256"], "system arbitration binding")
        system=stream_score(sys_rec["streams"],sys_rec["rate_assessment"],.95)
    # This module cannot verify corpus provenance, acoustic truth or real board measurements.
    return {"schema":"english-kws-industry-eval-report-v1","scope":design["scope"],"design_sha256":raw_digest(design),
            "lanes":results,"system_continuous_unintended":system,
            # Pooled checks are not condition-level or device qualification.
            "numeric_scope":"pooled_research_metrics_only",
            "numeric_all_checks":all(all(v["numeric_checks"].values()) for v in results.values()) and system is not None and system["bound_met"],
            "scene_qualification":"NOT_ESTABLISHED",
            "source_qualification_verified":False,"product_acceptance":"NOT_ESTABLISHED","promotion_allowed":False}

def read_pinned(path,pin):
    raw=Path(path).read_bytes();need(sha(pin) and hashlib.sha256(raw).hexdigest()==pin,"pinned file mismatch")
    return json.loads(raw)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for field in ("design","replay"):
        p.add_argument("--"+field,required=True);p.add_argument("--"+field+"-sha256",required=True)
    p.add_argument("--output",required=True);a=p.parse_args()
    out=evaluate(read_pinned(a.design,a.design_sha256), read_pinned(a.replay,a.replay_sha256))
    with open(a.output,"x",encoding="utf-8") as f:json.dump(out,f,ensure_ascii=False,indent=2,allow_nan=False);f.write("\n")
if __name__ == "__main__":main()
