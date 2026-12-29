from __future__ import annotations
import copy
import json
import sys
import unittest
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from contract import sha,canonical,verified_schedule,ROLES,PREFIX,TAIL

def digest(i):
    return f"{i:064x}"

def fixture(candidate="MERO"):
    rows=[];quartets=[];i=100
    for group in range(8):
        split="train" if group<6 else "development"
        for j in range(2):
            members=[]
            for role in ROLES:
                i+=1;ident=f"{group}-{j}-{role}";label=int(role=="HT")
                rows.append({"id":ident,"candidate":candidate,"role":split,"tier":"silver",
                             "generation_status":"success","research_class":label,
                             "training_eligible":split=="train",
                             "training_class":label if split=="train" else None,
                             "training_weight":1.0 if split=="train" else 0.0,
                             "optimizer_allowed":False,"locked_test_sealed":False,"calibration_sealed":False,
                             "source_group_id":f"G{group}","source_speaker_id":f"S{group}",
                             "voice_family":"FIXTURE_ONLY","pcm_sha256":digest(i),"base_wav_sha256":digest(i+3000)})
                members.append({"role":role,"row_id":ident,"pcm_sha256":digest(i),
                                "whole_phrase_verified":True,"stress_verified":True,
                                "reviewed_phones":list(PREFIX[role[0]]+TAIL[candidate][role[1]]),
                                "reviewer_ids":["fixture-reviewer-a","fixture-reviewer-b"],
                                "reviewer_evidence_sha256":[digest(i+1000),digest(i+2000)]})
            quartets.append({"match_group_id":f"{group}-{j}","members":members})
    manifest={"schema":"english-kws-dual-track-v7-training-snapshot-manifest-v1",
              "candidate":candidate,"source_plan_sha256":digest(1),"training_snapshot_allowed":True,
              "ctc_token_ids":[1,2,3],"rows":rows}
    snap={"candidate":candidate,"snapshot_sha256":digest(2),"source_plan_sha256":digest(1),
          "source_packet_files_manifest_sha256":digest(3)}
    for k in ("calibration_rows_included","locked_test_rows_included","calibration_labels_included",
              "locked_test_labels_included","calibration_audio_included","locked_test_audio_included",
              "locked_test_access_in_training_job"):snap[k]=False
    quals={"schema":"kws-v7-crossed-quartet-review-v1","candidate":candidate,
           "snapshot_sha256":digest(2),"source_plan_sha256":digest(1),"quartets":quartets}
    return manifest,snap,quals

def bind(m,s,q):
    """Only constructs dummy metadata fixture pins; no production release."""
    mr=canonical(m);s["manifest_sha256"]=sha(mr);q["manifest_sha256"]=sha(mr);qr=canonical(q)
    c=m["candidate"];other="VOSEN" if c=="MERO" else "MERO"
    binding={k:s[k] for k in ("snapshot_sha256","manifest_sha256","source_plan_sha256","source_packet_files_manifest_sha256")}
    binding["qualification_sha256"]=sha(qr)
    op={k:digest(50000+i) for i,k in enumerate(binding)}
    reg={"schema":"kws-v7-prefix-tail-registration-v1","enabled":True,"status":"REVIEWED_QUARTETS_BOUND",
         "scope":"research-only","promotion_allowed":False,"logical_updates":96,"row_presentations":384,
         "arms":["baseline","auxiliary"],"candidates":{c:binding,other:op}}
    rr=canonical(reg)
    return dict(candidate=c,registration_raw=rr,expected_registration_sha256=sha(rr),
                manifest_raw=mr,snapshot_info=s,qualification_raw=qr)

class TestContract(unittest.TestCase):
    def test_balanced_schedule_both_models(self):
        for c in ("MERO","VOSEN"):
            args=bind(*fixture(c));r=verified_schedule(**args)
            self.assertEqual(len(r["steps"]),96)
            self.assertEqual(sum(len(x["members"]) for x in r["steps"]),384)
            self.assertEqual(len({x["match_group_id"] for x in r["steps"]}),12)
            self.assertEqual(r["arm_schedule_sha256"]["baseline"],r["arm_schedule_sha256"]["auxiliary"])
            self.assertEqual(verified_schedule(**args),r)
            for qid in {q["match_group_id"] for q in r["steps"]}:
                self.assertEqual({q["gain"] for q in r["steps"] if q["match_group_id"]==qid},{0.75,1.0,1.25})
            for q in r["steps"]:
                self.assertEqual([m["role"] for m in q["members"]],list(ROLES))
                self.assertLess(int(q["source_group_id"][1:]),6)
    def test_three_quartets_gain_index_does_not_alias(self):
        m,s,q=fixture()
        extra=[]
        for item in q["quartets"]:
            if item["match_group_id"]=="0-0":
                z=copy.deepcopy(item);z["match_group_id"]="0-2"
                for j,mem in enumerate(z["members"]):
                    row=copy.deepcopy(next(r for r in m["rows"] if r["id"]==mem["row_id"]))
                    row["id"]="0-2-"+mem["role"];row["pcm_sha256"]=digest(900+j);row["base_wav_sha256"]=digest(9900+j)
                    m["rows"].append(row);mem["row_id"]=row["id"];mem["pcm_sha256"]=row["pcm_sha256"]
                extra.append(z)
        q["quartets"].extend(extra)
        r=verified_schedule(**bind(m,s,q))
        for n in ("0-0","0-1","0-2"):
            self.assertEqual({z["gain"] for z in r["steps"] if z["match_group_id"]==n},{0.75,1.0,1.25})
    def test_default_disabled_fails_before_snapshot(self):
        raw=(HERE/"registration-disabled.json").read_bytes()
        with self.assertRaisesRegex(ValueError,"NOT_BOUND"):
            verified_schedule(candidate="MERO",registration_raw=raw,expected_registration_sha256=sha(raw),
                              manifest_raw=b"NOT READ",snapshot_info={},qualification_raw=b"NOT READ")
    def test_registration_and_qualification_tamper(self):
        args=bind(*fixture())
        for k in ("registration_raw","manifest_raw","qualification_raw"):
            bad=dict(args);bad[k]+=b" "
            with self.assertRaises(ValueError):verified_schedule(**bad)
        bad=dict(args);bad["snapshot_info"]=dict(args["snapshot_info"],locked_test_audio_included=True)
        with self.assertRaisesRegex(ValueError,"SEALED_ROLE"):verified_schedule(**bad)
    def test_no_self_certification_by_changing_expected_pin(self):
        a=bind(*fixture());bad=dict(a);bad["qualification_raw"]=b"{}"
        with self.assertRaises(ValueError):verified_schedule(**bad)
    def test_preserve_group_cell_roles_and_review(self):
        variants=[
            ("role","HN"),
            ("reviewed_phones",["h","eɪ"]),
            ("whole_phrase_verified",False),
            ("stress_verified",False),
            ("reviewer_ids",["same","same"]),
            ("reviewer_evidence_sha256",[digest(2),digest(2)]),
            ("pcm_sha256",digest(9999)),
        ]
        for k,v in variants:
            m,s,q=fixture();q["quartets"][0]["members"][0][k]=v
            with self.subTest(k=k),self.assertRaises(ValueError):verified_schedule(**bind(m,s,q))
    def test_unknown_and_wrong_labels_never_eligible(self):
        for k,v in [("tier","unknown"),("research_class",0),("training_weight",True),("training_eligible",False),("candidate","VOSEN"),("optimizer_allowed",True),("calibration_sealed",True),("role","locked-test")]:
            m,s,q=fixture();m["rows"][0][k]=v
            with self.subTest(k=k),self.assertRaises(ValueError):verified_schedule(**bind(m,s,q))
    def test_dev_cannot_enter_optimizer(self):
        m,s,q=fixture();m["rows"][-1]["training_eligible"]=True
        with self.assertRaisesRegex(ValueError,"DEV_NEVER_OPTIMIZER"):verified_schedule(**bind(m,s,q))
    def test_cross_split_speaker_and_ancestor(self):
        for k,v in [("source_speaker_id","S0"),("source_group_id","G0"),("base_wav_sha256",digest(3101))]:
            m,s,q=fixture()
            for row in m["rows"][-8:]:row[k]=v
            with self.subTest(k=k),self.assertRaises(ValueError):verified_schedule(**bind(m,s,q))
    def test_group_speaker_and_ancestor_consistency_within_train(self):
        for field,value in [("source_speaker_id","S1"),("source_speaker_id","new-speaker"),("voice_family","different-family"),("base_wav_sha256",digest(3109))]:
            m,s,q=fixture()
            # Alter one complete TRAIN quartet, not an individual member.
            for row in m["rows"][:4]:row[field]=value
            with self.subTest(field=field,value=value),self.assertRaises(ValueError):verified_schedule(**bind(m,s,q))
    def test_duplicate_pcm_even_with_new_id(self):
        m,s,q=fixture();pcm=m["rows"][0]["pcm_sha256"];m["rows"][1]["pcm_sha256"]=pcm
        q["quartets"][0]["members"][1]["pcm_sha256"]=pcm
        with self.assertRaises(ValueError):verified_schedule(**bind(m,s,q))
    def test_incomplete_quartet_group(self):
        m,s,q=fixture();q["quartets"].pop()
        with self.assertRaisesRegex(ValueError,"MINIMUM"):verified_schedule(**bind(m,s,q))
    def test_candidate_binding_must_not_share_snapshot(self):
        args=bind(*fixture());r=json.loads(args["registration_raw"])
        r["candidates"]["VOSEN"]=copy.deepcopy(r["candidates"]["MERO"])
        raw=canonical(r);args.update(registration_raw=raw,expected_registration_sha256=sha(raw))
        with self.assertRaisesRegex(ValueError,"CANDIDATE_SPECIFIC"):verified_schedule(**args)
    def test_duplicate_json_key(self):
        args=bind(*fixture());raw=args["registration_raw"].replace(b'"enabled":true',b'"enabled":false,"enabled":true');args.update(registration_raw=raw,expected_registration_sha256=sha(raw))
        with self.assertRaisesRegex(ValueError,"DUPLICATE"):verified_schedule(**args)

if __name__=="__main__":unittest.main(verbosity=2)
