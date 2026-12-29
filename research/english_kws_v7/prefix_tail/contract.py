"""Metadata-only, prospective crossed-quartet admission/schedule preflight.

Never opens audio or model weights, imports torch, starts an optimizer, or
replaces the existing V7 snapshot verifier. Requires already independently
verified snapshot metadata and a trusted registration SHA from an external
release authority. No real registration is supplied by this module.
"""
from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
import re

ROLES = ("HT", "ST", "HN", "SN")
GAINS = (0.75, 1.0, 1.25)
LOGICAL_UPDATES = 96
ROW_PRESENTATIONS = 384
PREFIX = {"H": ("h", "eɪ"), "S": ("s", "eɪ")}
TAIL = {
    "MERO": {"T": ("m", "ɛ", "ɹ", "oʊ"), "N": ("m", "ɛ", "m", "oʊ")},
    "VOSEN": {"T": ("v", "oʊ", "s", "ə", "n"), "N": ("b", "oʊ", "s", "ə", "n")},
}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def digest(s) -> bool:
    return isinstance(s, str) and re.fullmatch(r"[0-9a-f]{64}", s) is not None


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False,
                      separators=(",", ":")).encode("utf-8")


def read(raw: bytes) -> dict:
    def unique(pairs):
        result = {}
        for name, value in pairs:
            need(name not in result, "DUPLICATE_JSON_KEY")
            result[name] = value
        return result
    need(isinstance(raw, bytes), "EXACT_JSON_BYTES_REQUIRED")
    def reject_nonfinite(value):
        raise ValueError("NONFINITE_JSON:" + value)
    try:
        result = json.loads(raw, object_pairs_hook=unique, parse_constant=reject_nonfinite)
    except (ValueError, TypeError, UnicodeDecodeError) as exc:
        raise ValueError("INVALID_OR_DUPLICATE_JSON") from exc
    need(isinstance(result, dict), "JSON_OBJECT_REQUIRED")
    return result


def verified_schedule(*, candidate: str, registration_raw: bytes,
                      expected_registration_sha256: str, manifest_raw: bytes,
                      snapshot_info: dict, qualification_raw: bytes) -> dict:
    """Bind reviewed quartet sidecar to caller-verified candidate snapshot.

    The expected registration digest MUST be independently trusted, not
    computed from the data supplied by a producer. The qualification digest
    pins the independent two-reviewer whole-word evidence. Digest checks do
    not authenticate people or certify the acoustic truth by themselves.
    Existing G3 snapshots/registrations do not include these crossed cells;
    the default disabled release is not sufficient for this entry.
    """
    need(candidate in TAIL, "INDEPENDENT_CANDIDATE_REQUIRED")
    need(digest(expected_registration_sha256) and sha(registration_raw) == expected_registration_sha256,
         "REGISTRATION_PIN_MISMATCH")
    reg = read(registration_raw)
    need(reg.get("schema") == "kws-v7-prefix-tail-registration-v1"
         and reg.get("enabled") is True and reg.get("status") == "REVIEWED_QUARTETS_BOUND"
         and reg.get("scope") == "research-only" and reg.get("promotion_allowed") is False,
         "PREFIX_TAIL_RELEASE_NOT_BOUND")
    need(reg.get("logical_updates") == LOGICAL_UPDATES and reg.get("row_presentations") == ROW_PRESENTATIONS
         and reg.get("arms") == ["baseline", "auxiliary"], "FIXED_PAIRED_BUDGET")
    bindings = reg.get("candidates")
    need(isinstance(bindings, dict) and set(bindings) == set(TAIL), "TWO_SEPARATE_CANDIDATE_BINDINGS")
    required = {"snapshot_sha256", "manifest_sha256", "source_plan_sha256",
                "source_packet_files_manifest_sha256", "qualification_sha256"}
    for binding in bindings.values():
        need(isinstance(binding, dict) and set(binding) == required and all(digest(x) for x in binding.values()),
             "PINNED_CANDIDATE_BINDING")
    need(bindings["MERO"]["snapshot_sha256"] != bindings["VOSEN"]["snapshot_sha256"]
         and bindings["MERO"]["manifest_sha256"] != bindings["VOSEN"]["manifest_sha256"]
         and bindings["MERO"]["qualification_sha256"] != bindings["VOSEN"]["qualification_sha256"],
         "CANDIDATE_SPECIFIC_SNAPSHOT_AND_REVIEW")
    pin = bindings[candidate]
    need(isinstance(snapshot_info, dict) and snapshot_info.get("candidate") == candidate
         and all(snapshot_info.get(k) == pin[k] for k in
                 ("snapshot_sha256", "manifest_sha256", "source_plan_sha256", "source_packet_files_manifest_sha256"))
         and sha(manifest_raw) == pin["manifest_sha256"] and sha(qualification_raw) == pin["qualification_sha256"],
         "VERIFIED_SNAPSHOT_AND_QUALIFICATION_BINDING")
    # Current G3 verifier keys, all must remain false for inaccessible scopes.
    for key in ("calibration_rows_included", "locked_test_rows_included",
                "calibration_labels_included", "locked_test_labels_included",
                "calibration_audio_included", "locked_test_audio_included",
                "locked_test_access_in_training_job"):
        need(snapshot_info.get(key) is False, "SEALED_ROLE_EXCLUDED:" + key)
    manifest = read(manifest_raw)
    need(manifest.get("schema") == "english-kws-dual-track-v7-training-snapshot-manifest-v1"
         and manifest.get("candidate") == candidate
         and manifest.get("source_plan_sha256") == pin["source_plan_sha256"]
         and manifest.get("training_snapshot_allowed") is True
         and manifest.get("ctc_token_ids") == [1, 2, 3], "VERIFIED_MANIFEST_REQUIRED")
    rows = manifest.get("rows")
    need(isinstance(rows, list) and rows, "MANIFEST_ROWS")
    row_by_id = {}
    for row in rows:
        need(isinstance(row, dict) and isinstance(row.get("id"), str) and row["id"]
             and row["id"] not in row_by_id and row.get("role") in ("train", "development")
             and row.get("candidate") == candidate, "MANIFEST_ROLE_AND_UNIQUE_ROW")
        row_by_id[row["id"]] = row
    quals = read(qualification_raw)
    need(quals.get("schema") == "kws-v7-crossed-quartet-review-v1"
         and quals.get("candidate") == candidate and quals.get("snapshot_sha256") == pin["snapshot_sha256"]
         and quals.get("manifest_sha256") == pin["manifest_sha256"]
         and quals.get("source_plan_sha256") == pin["source_plan_sha256"], "REVIEW_PACKET_IDENTITY")
    items = quals.get("quartets")
    need(isinstance(items, list) and items, "REVIEWED_QUARTETS_REQUIRED")
    seen_rows, seen_pcm, seen_groups = set(), set(), set()
    # Distinct components must not straddle TRAIN/DEV or duplicate an ancestor.
    source_roles, speaker_roles, ancestors = {}, {}, {}
    group_identity, speaker_group = {}, {}
    groups = {"train": defaultdict(list), "development": defaultdict(list)}
    for item in items:
        need(isinstance(item, dict) and isinstance(item.get("match_group_id"), str)
             and item["match_group_id"] and item["match_group_id"] not in seen_groups
             and isinstance(item.get("members"), list) and len(item["members"]) == 4, "QUARTET_ID_AND_MEMBERS")
        seen_groups.add(item["match_group_id"])
        members = item["members"]
        need(all(isinstance(m, dict) for m in members)
             and tuple(m.get("role") for m in members) == ROLES, "EXACT_ORDERED_QUADRANTS")
        shared = set()
        quartet = []
        for m in members:
            ident = m.get("row_id")
            need(isinstance(ident, str) and ident in row_by_id and ident not in seen_rows, "UNIQUE_ADMITTED_MEMBER")
            row = row_by_id[ident]
            expected = list(PREFIX[m["role"][0]] + TAIL[candidate][m["role"][1]])
            evidence = m.get("reviewer_evidence_sha256")
            reviewers = m.get("reviewer_ids")
            need(row.get("pcm_sha256") == m.get("pcm_sha256") and digest(row.get("pcm_sha256"))
                 and row["pcm_sha256"] not in seen_pcm and m.get("reviewed_phones") == expected
                 and m.get("whole_phrase_verified") is True and m.get("stress_verified") is True
                 and isinstance(reviewers, list) and len(reviewers) == 2
                 and all(isinstance(x,str) and x for x in reviewers) and len(set(reviewers)) == 2
                 and isinstance(evidence, list) and len(evidence) == 2
                 and all(digest(x) for x in evidence) and len(set(evidence)) == 2,
                 "INDEPENDENT_WHOLE_PHRASE_REVIEW_AND_PCM")
            seen_rows.add(ident)
            seen_pcm.add(row["pcm_sha256"])
            role = row["role"]
            label = int(m["role"] == "HT")
            need(row.get("tier") == "silver" and row.get("generation_status") == "success"
                 and row.get("research_class") == label and type(row.get("research_class")) is int
                 and row.get("optimizer_allowed") is False and row.get("locked_test_sealed") is False
                 and row.get("calibration_sealed") is False, "CANDIDATE_RELATIVE_ADMISSION")
            weight = row.get("training_weight")
            if role == "train":
                need(row.get("training_eligible") is True and row.get("training_class") == label
                     and type(row.get("training_class")) is int and type(weight) in (float, int)
                     and weight == 1.0, "TRAIN_ROW_ELIGIBILITY")
            else:
                need(row.get("training_eligible") is False and row.get("training_class") is None
                     and type(weight) in (float, int) and weight == 0.0, "DEV_NEVER_OPTIMIZER")
            group, speaker, family = (row.get(k) for k in ("source_group_id","source_speaker_id","voice_family"))
            need(all(isinstance(x,str) and x for x in (group,speaker,family)), "SOURCE_LINEAGE")
            need(source_roles.setdefault(group,role)==role and speaker_roles.setdefault(speaker,role)==role,
                 "SPLIT_SOURCE_OVERLAP")
            need(group_identity.setdefault(group,(speaker,family))==(speaker,family)
                 and speaker_group.setdefault(speaker,group)==group, "SOURCE_COMPONENT_IDENTITY")
            ancestor = row.get("base_wav_sha256")
            if ancestor is not None:
                need(digest(ancestor) and ancestors.setdefault(ancestor,(role,group))==(role,group), "SPLIT_ANCESTRY_OVERLAP")
            shared.add((role,group,speaker,family))
            quartet.append({"role":m["role"],"id":ident,"pcm_sha256":row["pcm_sha256"]})
        need(len(shared)==1, "MATCHED_SOURCE_QUARTET_REQUIRED")
        role,group,speaker,family=next(iter(shared))
        groups[role][group].append({"match_group_id":item["match_group_id"],"source_group_id":group,
                                    "speaker":speaker,"family":family,"members":quartet})
    need(len(groups["train"])==6 and len(groups["development"])==2,
         "EXACT_SIX_TRAIN_TWO_DEV_GROUPS")
    need(len(speaker_roles)==8, "DISTINCT_SOURCE_SPEAKERS")
    need(all(2<=len(qs)<=5 for qs in groups["train"].values())
         and all(len(qs)>=2 for qs in groups["development"].values()), "QUARTET_COVERAGE_AND_MINIMUM")
    train = {k:sorted(qs,key=lambda q:q["match_group_id"]) for k,qs in groups["train"].items()}
    order = sorted(train)
    steps = []
    for step in range(LOGICAL_UPDATES):
        group = order[step%len(order)]
        index = step//len(order)
        q = train[group][index%len(train[group])]
        visit = index // len(train[group])
        offset = int(sha(q["match_group_id"].encode())[:8],16) % len(GAINS)
        steps.append({"logical_step":step,"quartet_visit":visit,"gain":GAINS[(offset+visit)%len(GAINS)],**q})
    consumed = {q["match_group_id"] for q in steps}
    need(consumed == {q["match_group_id"] for qs in train.values() for q in qs}, "ALL_REGISTERED_TRAIN_QUARTETS_CONSUMED")
    gains_by_quartet=defaultdict(set)
    for x in steps:gains_by_quartet[x["match_group_id"]].add(x["gain"])
    need(all(v==set(GAINS) for v in gains_by_quartet.values()), "ALL_REGISTERED_QUARTETS_VISIT_ALL_GAINS")
    need(sum(len(s["members"]) for s in steps)==ROW_PRESENTATIONS
         and set(Counter(s["source_group_id"] for s in steps).values())=={16}, "ROW_FORWARD_BUDGET")
    # Same bytes are consumed by baseline and auxiliary arms; logical updates
    # change prospectively to keep 384 row presentations, compared only to
    # each other and not the historical 192-update pair experiment.
    schedule = {"schema":"kws-v7-prefix-tail-schedule-v1","candidate":candidate,
                "registration_sha256":expected_registration_sha256,"snapshot_sha256":pin["snapshot_sha256"],
                "qualification_sha256":pin["qualification_sha256"],
                "logical_updates":LOGICAL_UPDATES,"row_presentations":ROW_PRESENTATIONS,
                "scope":"metadata-only; no audio/optimizer/runtime access",
                "steps":steps,"development":{k:sorted(qs,key=lambda q:q["match_group_id"]) for k,qs in groups["development"].items()}}
    schedule["schedule_sha256"]=sha(canonical(schedule))
    schedule["arm_schedule_sha256"]={a:schedule["schedule_sha256"] for a in reg["arms"]}
    return schedule
