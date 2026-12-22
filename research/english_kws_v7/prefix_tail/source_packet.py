"""Prospective crossed-source packet to byte-verified candidate schedule.

Not a G3 release or optimizer entry point. Trusted caller pins must come from
an independent release authority. Neither this verifier nor the review
attestations authenticate humans or certify the scientific truth of speech.
"""
from __future__ import annotations
from dataclasses import dataclass
from collections import defaultdict
from pathlib import Path
from types import MappingProxyType
import io
import re
import wave

from contract import (canonical, read, sha, digest, need, verified_schedule,
                      ROLES, PREFIX, TAIL)
from normalization import FIXTURE_ID, FFMPEG_ID, fixture_transform, ffmpeg_recompute

PACKET_SCHEMA = "kws-v7-crossed-source-packet-v1"
PLAN_SCHEMA = "kws-v7-crossed-source-plan-v1"
REVIEW_SCHEMA = "kws-v7-crossed-open-review-v1"
FIELDS = {"path", "bytes", "sha256"}
SEALED = ("calibration_rows_included", "locked_test_rows_included",
          "calibration_labels_included", "locked_test_labels_included",
          "calibration_audio_included", "locked_test_audio_included",
          "locked_test_access_in_training_job")
ROW_FIELDS = {"id", "split", "quadrant", "match_group_id", "source_group_id",
              "speaker_id", "speaker_ancestor_ids", "renderer_family",
              "renderer_revision_sha256", "generation_receipt_sha256",
              "source_original_wav_sha256", "wav_sha256", "pcm_sha256"}
REVIEW_FIELDS = {"id", "pcm_sha256", "wav_sha256", "heard_phones",
                 "heard_stress", "whole_phrase_verified", "uncertain",
                 "stress_verified"}


def identifier(v):
    return isinstance(v, str) and re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", v) is not None


def is_real_file(p):
    return p.is_file() and not p.is_symlink()


def checked_file(root, name, entry, max_bytes):
    p = root / name
    need(is_real_file(p), "REGULAR_PACKET_FILE:" + name)
    need(type(entry["bytes"]) is int and 0 < entry["bytes"] <= max_bytes
         and p.stat().st_size == entry["bytes"], "PACKET_SIZE:" + name)
    raw = p.read_bytes()
    need(len(raw) == entry["bytes"] and sha(raw) == entry["sha256"], "PACKET_BYTES:" + name)
    return raw


def expected_phones(candidate, quadrant):
    if quadrant == "CROSS_WAKE":
        other = "MERO" if candidate == "VOSEN" else "VOSEN"
        return list(PREFIX["H"] + TAIL[other]["T"])
    return list(PREFIX[quadrant[0]] + TAIL[candidate][quadrant[1]])


def expected_stress(candidate, quadrant):
    # Lexical primary stress on the prefix vowel and first name vowel.
    # This is the preregistered target, not a renderer label.
    phones = expected_phones(candidate, quadrant)
    return [i for i in (1, 3) if i < len(phones)]


@dataclass(frozen=True)
class Prepared:
    manifest_raw: bytes
    snapshot_raw: bytes
    qualification_raw: bytes
    snapshot_info: dict
    pcm_by_id: dict
    cross_wake: tuple
    mode: str


def prepare_packet(root, *, candidate, expected_files_sha256, expected_plan_sha256, mode,
                   ffmpeg_path=None, trusted_normalizer=None):
    """Validate a sealed source packet, then derive snapshot bytes; no write/fit.

    Preparation requires independently supplied input pins; it does not mint
    a registration or provide optimizer authority. All files are bounded.
    """
    need(candidate in TAIL and mode in ("fixture-only", "research-only"), "PACKET_SCOPE")
    need(digest(expected_files_sha256) and digest(expected_plan_sha256), "EXTERNAL_INPUT_PINS_REQUIRED")
    root = Path(root)
    need(root.is_dir() and not root.is_symlink(), "PACKET_ROOT")
    # Refuse unexpected names before opening any audio, including sealed roles.
    fixed = {"FILES.json", "PLAN.json", "REVIEW-A.json", "REVIEW-B.json", "audio", "source", "generation"}
    need({p.name for p in root.iterdir()} == fixed, "PACKET_ROOT_INVENTORY")
    audio = root / "audio"
    need(all((root / name).is_dir() and not (root / name).is_symlink()
             for name in ("audio","source","generation")), "PACKET_AUDIO_DIR")
    ip = root / "FILES.json"
    need(is_real_file(ip) and 0 < ip.stat().st_size <= 100_000, "FILES_INVENTORY_SIZE")
    invraw = ip.read_bytes()
    need(sha(invraw) == expected_files_sha256, "EXTERNAL_FILES_PIN_MISMATCH")
    inv = read(invraw)
    need(set(inv) == {"schema", "candidate", "mode", "files"}
         and inv["schema"] == PACKET_SCHEMA and inv["candidate"] == candidate
         and inv["mode"] == mode and isinstance(inv["files"], list), "PACKET_INVENTORY_SCHEMA")
    by = {}
    for v in inv["files"]:
        need(isinstance(v, dict) and set(v) == FIELDS and isinstance(v["path"], str)
             and v["path"] not in by and digest(v["sha256"]), "UNIQUE_PACKET_FILE")
        name = v["path"]
        need(name in fixed - {"FILES.json","audio","source","generation"} or
             any(name.startswith(prefix+"/") and name.endswith(suffix)
                 and identifier(name[len(prefix)+1:-len(suffix)])
                 for prefix,suffix in (("audio",".wav"),("source",".wav"),("generation",".json"))), "PACKET_PATH_SCOPE")
        by[name] = v
    need(set(by).issuperset({"PLAN.json","REVIEW-A.json","REVIEW-B.json"}), "PACKET_REQUIRED_FILES")
    need(by["PLAN.json"]["sha256"] == expected_plan_sha256, "EXTERNAL_PLAN_PIN_MISMATCH")
    planraw = checked_file(root, "PLAN.json", by["PLAN.json"], 250_000)
    plan = read(planraw)
    need(set(plan) == {"schema","candidate","mode","window_samples","reviewer_ids","rows"}
         and plan["schema"] == PLAN_SCHEMA and plan["candidate"] == candidate
         and plan["mode"] == mode, "CROSSED_PLAN_SCHEMA")
    samples = plan["window_samples"]
    need(type(samples) is int and 16000 <= samples <= 64000 and samples % 160 == 0,
         "FIXED_PCM_WINDOW")
    reviewers = plan["reviewer_ids"]
    need(isinstance(reviewers,list) and len(reviewers)==2
         and all(identifier(x) for x in reviewers) and len(set(reviewers))==2, "DISTINCT_REVIEWER_IDENTITIES")
    # Fixture scope stays unmistakable; never silently elevate to research scope.
    need((mode == "fixture-only" and all(x.startswith("fixture-") for x in reviewers)) or
         (mode == "research-only" and all(not x.startswith("fixture-") for x in reviewers)), "FIXTURE_REVIEWER_SCOPE")
    rows = plan["rows"]
    need(isinstance(rows,list) and 68 <= len(rows) <= 140, "BOUNDED_PACKET_ROWS")
    index = {}; groups={}; ancestors={}; speakers={}; wavs=set(); pcms=set(); origs=set()
    quartet_rows=defaultdict(list); cross_by_group=defaultdict(list); groups_by_split=defaultdict(set)
    for row in rows:
        need(isinstance(row,dict) and set(row)==ROW_FIELDS, "PLAN_ROW_FIELDS")
        i,split,q,mg,g,speaker,family = (row[k] for k in
          ("id","split","quadrant","match_group_id","source_group_id","speaker_id","renderer_family"))
        need(all(identifier(x) for x in (i,g,speaker,family)) and i not in index
             and split in ("train","development") and q in (*ROLES,"CROSS_WAKE"),
             "PLAN_ROLE_ID")
        need(all(digest(row[k]) for k in ("renderer_revision_sha256","generation_receipt_sha256",
             "source_original_wav_sha256","wav_sha256","pcm_sha256")), "SOURCE_PROVENANCE_DIGESTS")
        need(row["wav_sha256"] not in wavs and row["pcm_sha256"] not in pcms
             and row["source_original_wav_sha256"] not in origs, "DUPLICATE_WAVEFORM_OR_ORIGINAL")
        wavs.add(row["wav_sha256"]);pcms.add(row["pcm_sha256"]);origs.add(row["source_original_wav_sha256"])
        lineage=row["speaker_ancestor_ids"]
        need(isinstance(lineage,list) and lineage and all(identifier(x) for x in lineage)
             and len(lineage)==len(set(lineage)), "REQUIRED_SPEAKER_ANCESTRY")
        identity=(split,speaker,family,row["renderer_revision_sha256"],tuple(sorted(lineage)))
        need(groups.setdefault(g,identity)==identity and speakers.setdefault(speaker,g)==g,
             "SOURCE_GROUP_IDENTITY")
        need(all(ancestors.setdefault(a,g)==g for a in lineage), "SOURCE_ANCESTRY_OVERLAP")
        groups_by_split[split].add(g)
        index[i]=row
        if q=="CROSS_WAKE":
            need(split=="development" and mg is None, "CROSS_WAKE_DEV_ONLY")
            cross_by_group[g].append(i)
        else:
            need(identifier(mg), "MATCH_GROUP_ID")
            quartet_rows[mg].append(row)
    need(len(groups_by_split["train"])==6 and len(groups_by_split["development"])==2,
         "SIX_TRAIN_TWO_DEV_GROUPS")
    counts=defaultdict(int)
    for mg, members in quartet_rows.items():
        need(len(members)==4 and {r["quadrant"] for r in members}==set(ROLES)
             and len({r["source_group_id"] for r in members})==1, "COMPLETE_MATCHED_QUARTET")
        counts[members[0]["source_group_id"]]+=1
    need(all(2<=counts[g]<=5 for g in groups_by_split["train"])
         and all(counts[g]==2 for g in groups_by_split["development"]), "FIXED_MATCHED_DEV_ROSTER")
    need(set(cross_by_group)==groups_by_split["development"] and all(len(v)==2 for v in cross_by_group.values()),
         "FOUR_SEPARATE_CROSS_WAKE_DEV_CONTROLS")
    paths={f"{folder}/{i}{suffix}" for i in index for folder,suffix in
           (("audio",".wav"),("source",".wav"),("generation",".json"))}
    need(set(by)==paths|{"PLAN.json","REVIEW-A.json","REVIEW-B.json"}, "PACKET_EXACT_INVENTORY")
    for folder,suffix in (("audio",".wav"),("source",".wav"),("generation",".json")):
        dd=root/folder
        need({p.name for p in dd.iterdir()}=={i+suffix for i in index}
             and all(is_real_file(p) for p in dd.iterdir()), "NO_EXTRA_OR_LINK_AUDIO")
    # Review actual receipts: same PCM and full open phonetic transcription,
    # distinct reviewers and order attestations. No automatic observation used.
    review_by=[]; order_ids=set(); review_orders=[]
    for pos, name in enumerate(("REVIEW-A.json","REVIEW-B.json")):
        rr=checked_file(root,name,by[name],500_000); review=read(rr)
        need(set(review)=={"schema","candidate","mode","reviewer_id","order_id","source_plan_sha256",
             "open_blind_review_attested","rows"} and review["schema"]==REVIEW_SCHEMA
             and review["candidate"]==candidate and review["mode"]==mode
             and review["reviewer_id"]==reviewers[pos] and review["source_plan_sha256"]==expected_plan_sha256
             and review["open_blind_review_attested"] is True
             and identifier(review["order_id"]) and review["order_id"] not in order_ids
             and isinstance(review["rows"],list), "REVIEW_RECEIPT_BINDING")
        order_ids.add(review["order_id"]); rb={}
        for item in review["rows"]:
            need(isinstance(item,dict) and set(item)==REVIEW_FIELDS and item["id"] in index
                 and item["id"] not in rb,"REVIEW_ROW_ID_AND_FIELDS")
            row=index[item["id"]];q=row["quadrant"]
            need(item["pcm_sha256"]==row["pcm_sha256"] and item["wav_sha256"]==row["wav_sha256"]
                 and item["heard_phones"]==expected_phones(candidate,q)
                 and item["heard_stress"]==expected_stress(candidate,q)
                 and all(type(z) is int for z in item["heard_stress"])
                 and item["whole_phrase_verified"] is True and item["stress_verified"] is True
                 and item["uncertain"] is False,"COMPLETE_PHRASE_REVIEW_REQUIRED")
            rb[item["id"]]=sha(canonical({"reviewer_id":reviewers[pos],"receipt_sha256":sha(rr),"row":item}))
        need(set(rb)==set(index),"REVIEW_EXACT_ROSTER")
        review_orders.append(tuple(rb));review_by.append(rb)
    need(review_orders[0]!=review_orders[1],"REVIEW_ACTUAL_ORDER_DISTINCT")
    # No WAV opened until structural, review and bounded inventory checks pass.
    pcm={}; normalization_evidence={}
    for i,row in sorted(index.items()):
        name=f"audio/{i}.wav"; original=f"source/{i}.wav"; generation=f"generation/{i}.json"
        need(by[name]["sha256"]==row["wav_sha256"]
             and by[original]["sha256"]==row["source_original_wav_sha256"]
             and by[generation]["sha256"]==row["generation_receipt_sha256"],"WAV_PLAN_PIN")
        original_raw=checked_file(root,original,by[original],1_000_000)
        try:
            with wave.open(io.BytesIO(original_raw),"rb") as ow:
                need(ow.getnchannels()==1 and ow.getsampwidth()==2 and 8000<=ow.getframerate()<=48000
                     and 0<ow.getnframes()<=ow.getframerate()*10 and ow.getcomptype()=="NONE","ORIGINAL_WAV_FORMAT")
                original_format=(ow.getframerate(),ow.getnframes())
                original_pcm=ow.readframes(ow.getnframes())
                need(len(original_pcm)==2*ow.getnframes(),"ORIGINAL_WAV_LENGTH")
        except (wave.Error,EOFError) as exc:
            raise ValueError("INVALID_ORIGINAL_WAV") from exc
        gr=read(checked_file(root,generation,by[generation],20_000))
        generation_fields={"schema","candidate","mode","id","source_group_id","speaker_id",
                       "renderer_revision_sha256","source_original_wav_sha256","wav_sha256",
                       "pcm_sha256","generation_status","normalization_id"}
        if gr.get("normalization_id")==FFMPEG_ID:generation_fields.add("normalization_evidence")
        need(set(gr)==generation_fields
             and gr["schema"]=="kws-v7-crossed-generation-receipt-v1"
             and gr["candidate"]==candidate and gr["mode"]==mode and gr["id"]==i
             and gr["source_group_id"]==row["source_group_id"] and gr["speaker_id"]==row["speaker_id"]
             and all(gr[k]==row[k] for k in ("renderer_revision_sha256","source_original_wav_sha256",
                 "wav_sha256","pcm_sha256")) and gr["generation_status"]=="success"
             and gr["normalization_id"] in (("fixture-identity",FIXTURE_ID,FFMPEG_ID) if mode=="fixture-only" else
                 ("identity-16k-pcm16-v1","externally-reviewed-view-v1",FFMPEG_ID)), "GENERATION_RECEIPT_BINDING")
        # Preserve original bytes and the exact independently reviewed view.
        # This verifies the receipt binding, not the renderer's claimed
        # conversion algorithm; that provenance still requires independent review.
        raw=checked_file(root,name,by[name],2*samples+4096)
        try:
            with wave.open(io.BytesIO(raw),"rb") as w:
                need((w.getnchannels(),w.getsampwidth(),w.getframerate(),w.getnframes(),w.getcomptype())
                     ==(1,2,16000,samples,"NONE"),"EXACT_PCM16_MONO_16K_WINDOW")
                payload=w.readframes(samples)
                need(not w.readframes(1),"PCM_EXTRA_FRAMES")
        except (wave.Error,EOFError) as exc:
            raise ValueError("INVALID_PCM_WAV") from exc
        need(len(payload)==2*samples and any(payload) and sha(payload)==row["pcm_sha256"],"EXACT_PCM_HASH")
        if gr["normalization_id"] in ("fixture-identity","identity-16k-pcm16-v1"):
            need(original_format==(16000,samples) and original_pcm==payload,"IDENTITY_NORMALIZATION_MISMATCH")
            normalization_evidence[i]={"status":"IDENTITY_RECOMPUTED","pcm_sha256":sha(payload)}
        elif gr["normalization_id"]==FIXTURE_ID:
            need(mode=="fixture-only" and fixture_transform(original_pcm,original_format[0],samples)==payload,
                 "FIXTURE_TRANSFORM_MISMATCH")
            normalization_evidence[i]={"status":"FIXTURE_TRANSFORM_RECOMPUTED","pcm_sha256":sha(payload)}
        elif gr["normalization_id"]==FFMPEG_ID:
            need(ffmpeg_path is not None and trusted_normalizer is not None,"TRUSTED_NORMALIZER_REQUIRED")
            recomputed,evidence=ffmpeg_recompute(original_raw,input_samples=original_format[1],
                 input_rate=original_format[0],window_samples=samples,path=ffmpeg_path,
                 trusted_runtime=trusted_normalizer)
            need(recomputed==payload and gr["normalization_evidence"]==evidence,
                 "RECOMPUTED_NORMALIZATION_MISMATCH")
            normalization_evidence[i]={"status":"PINNED_TRANSFORM_RECOMPUTED","evidence":evidence}
        else:
            normalization_evidence[i]={"status":"EXTERNALLY_REVIEWED_VIEW_NOT_RECOMPUTED","pcm_sha256":sha(payload)}
        pcm[i]=payload
    manifest_rows=[]
    for i,r in sorted(index.items()):
        if r["quadrant"]=="CROSS_WAKE":continue
        train=r["split"]=="train";label=int(r["quadrant"]=="HT")
        manifest_rows.append({"id":i,"candidate":candidate,"role":r["split"],"tier":"silver",
          "generation_status":"success","research_class":label,"training_eligible":train,
          "training_class":label if train else None,"training_weight":1.0 if train else 0.0,
          "optimizer_allowed":False,"locked_test_sealed":False,"calibration_sealed":False,
          "source_group_id":r["source_group_id"],"source_speaker_id":r["speaker_id"],
          "voice_family":r["renderer_family"],"pcm_sha256":r["pcm_sha256"],
          "base_wav_sha256":r["source_original_wav_sha256"]})
    # This is the existing scheduler's projection only; the snapshot's new
    # schema/authority prevents it being mistaken for a legacy G3 bundle.
    manifest={"schema":"english-kws-dual-track-v7-training-snapshot-manifest-v1",
          "candidate":candidate,"source_plan_sha256":expected_plan_sha256,
          "training_snapshot_allowed":True,"ctc_token_ids":[1,2,3],"rows":manifest_rows,
          "projection_scope":mode,"projection_authority":"prospective-crossed-scheduler-only"}
    mr=canonical(manifest)
    cross=tuple({"id":i,"group":index[i]["source_group_id"],"pcm_sha256":index[i]["pcm_sha256"],
                 "expected_other_wake": "MERO" if candidate=="VOSEN" else "VOSEN"}
                for g in sorted(cross_by_group) for i in sorted(cross_by_group[g]))
    snapshot={"schema":"kws-v7-crossed-byte-snapshot-v1","candidate":candidate,"mode":mode,
             "manifest_sha256":sha(mr),"source_plan_sha256":expected_plan_sha256,
             "source_packet_files_manifest_sha256":expected_files_sha256,"window_samples":samples,
             "cross_wake":list(cross),"normalization_evidence":normalization_evidence,"optimizer_authority":False,"promotion_allowed":False,
             **{k:False for k in SEALED}}
    sr=canonical(snapshot);info={**snapshot,"snapshot_sha256":sha(sr)}
    qs=[]
    for mg, members in sorted(quartet_rows.items()):
        mm=[]
        for row in sorted(members,key=lambda z:ROLES.index(z["quadrant"])):
            i=row["id"];q=row["quadrant"]
            mm.append({"role":q,"row_id":i,"pcm_sha256":row["pcm_sha256"],
             "whole_phrase_verified":True,"stress_verified":True,
             "reviewed_phones":expected_phones(candidate,q),"reviewer_ids":reviewers,
             "reviewer_evidence_sha256":[x[i] for x in review_by]})
        qs.append({"match_group_id":mg,"members":mm})
    qr=canonical({"schema":"kws-v7-crossed-quartet-review-v1","candidate":candidate,
         "snapshot_sha256":sha(sr),"manifest_sha256":sha(mr),"source_plan_sha256":expected_plan_sha256,
         "quartets":qs})
    return Prepared(mr,sr,qr,info,MappingProxyType(pcm),cross,mode)


def verify_registered_packet(root, *, candidate, registration_raw, expected_registration_sha256, mode,
                             ffmpeg_path=None, trusted_normalizer=None):
    """End-to-end actual source bytes to scheduler; never authorizes optimizer."""
    need(digest(expected_registration_sha256) and sha(registration_raw)==expected_registration_sha256,
         "REGISTRATION_PIN_MISMATCH")
    reg=read(registration_raw)
    need(reg.get("schema")=="kws-v7-prefix-tail-registration-v1" and reg.get("enabled") is True
         and reg.get("status")=="REVIEWED_QUARTETS_BOUND" and reg.get("promotion_allowed") is False
         and reg.get("scope")=="research-only","PREFIX_TAIL_RELEASE_NOT_BOUND")
    bindings=reg.get("candidates")
    need(candidate in TAIL and isinstance(bindings,dict) and set(bindings)==set(TAIL)
         and isinstance(bindings[candidate],dict),"CANDIDATE_PACKET_PIN")
    pin=bindings[candidate]
    packet=prepare_packet(root,candidate=candidate,
         expected_files_sha256=pin.get("source_packet_files_manifest_sha256"),
         expected_plan_sha256=pin.get("source_plan_sha256"),mode=mode,ffmpeg_path=ffmpeg_path,
         trusted_normalizer=trusted_normalizer)
    schedule=verified_schedule(candidate=candidate,registration_raw=registration_raw,
         expected_registration_sha256=expected_registration_sha256,manifest_raw=packet.manifest_raw,
         snapshot_info=packet.snapshot_info,qualification_raw=packet.qualification_raw)
    train_ids={m["id"] for step in schedule["steps"] for m in step["members"]}
    dev_ids={m["id"] for groups in schedule["development"].values() for q in groups for m in q["members"]}
    cross_ids={r["id"] for r in packet.cross_wake}
    need(len(dev_ids)==16 and len(cross_ids)==4 and not (train_ids&dev_ids or train_ids&cross_ids or dev_ids&cross_ids)
         and train_ids|dev_ids|cross_ids==set(packet.pcm_by_id),"SCHEDULE_AND_VERIFIED_PCM_CLOSURE")
    return {"packet":packet,"schedule":schedule,"train_ids":frozenset(train_ids),
         "development_ids":frozenset(dev_ids),"cross_wake_ids":frozenset(cross_ids),
         "train_pcm":MappingProxyType({i:packet.pcm_by_id[i] for i in train_ids}),
         "development_pcm":MappingProxyType({i:packet.pcm_by_id[i] for i in dev_ids}),
         "cross_wake_pcm":MappingProxyType({i:packet.pcm_by_id[i] for i in cross_ids}),
         "optimizer_authority":False,"promotion_allowed":False}
