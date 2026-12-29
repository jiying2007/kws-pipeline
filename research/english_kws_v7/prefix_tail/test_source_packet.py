"""Constructed non-speech WAV fixtures ONLY. Never outputs a release."""
from __future__ import annotations
import copy, hashlib, io, json, random, struct, tempfile, unittest, wave
from unittest.mock import patch
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from contract import canonical, sha, ROLES
from normalization import FIXTURE_ID, FFMPEG_ID, PROFILE_SHA, fixture_box3, fixture_transform, ffmpeg_recompute
from source_packet import (prepare_packet, verify_registered_packet, expected_phones,
                           expected_stress, PACKET_SCHEMA, PLAN_SCHEMA, REVIEW_SCHEMA)

MODE="fixture-only"; N=16000

def write(root,name,value):
    p=root/name; p.parent.mkdir(exist_ok=True,parents=True)
    p.write_bytes(canonical(value) if isinstance(value,dict) else value)

def makewav(pcm,rate=16000):
    f=io.BytesIO()
    with wave.open(f,"wb") as w:
        w.setnchannels(1);w.setsampwidth(2);w.setframerate(rate);w.writeframes(pcm)
    return f.getvalue()

def readjson(root,name):return json.loads((root/name).read_bytes())

def inventory(root,candidate):
    names=sorted(["PLAN.json","REVIEW-A.json","REVIEW-B.json"]+
      [str(p.relative_to(root)) for folder in ("audio","source","generation") for p in (root/folder).iterdir()])
    vals=[dict(path=n,bytes=(root/n).stat().st_size,sha256=sha((root/n).read_bytes())) for n in names]
    write(root,"FILES.json",dict(schema=PACKET_SCHEMA,candidate=candidate,mode=MODE,files=vals))
    return sha((root/"FILES.json").read_bytes()),sha((root/"PLAN.json").read_bytes())

def packet(root,candidate):
    root.mkdir();rows=[];reviewers=["fixture-A","fixture-B"]
    seed=913 if candidate=="MERO" else 1771
    for g in range(8):
        split="train" if g<6 else "development"
        for j,q in [(j,q) for j in range(2) for q in ROLES]+([] if g<6 else [(j,"CROSS_WAKE") for j in range(2)]):
            ident=f"R{g}-{j}-{q}"
            # Non-speech artificial bytes; unique pulse pattern, no recorded or synthesized voices.
            rng=random.Random(seed+len(rows))
            pcm=struct.pack("<"+"h"*N,*[rng.randrange(-400,401) for _ in range(N)])
            wav=makewav(pcm)
            write(root,f"audio/{ident}.wav",wav)
            write(root,f"source/{ident}.wav",wav)
            row=dict(id=ident,split=split,quadrant=q,match_group_id=None if q=="CROSS_WAKE" else f"G{g}-{j}",
                source_group_id=f"G{g}",speaker_id=f"fixture-S{g}",speaker_ancestor_ids=[f"fixture-lineage-{g}"],
                renderer_family="fixture-nonspeech",renderer_revision_sha256=sha(b"fixture-renderer"),
                source_original_wav_sha256=sha(wav),wav_sha256=sha(wav),pcm_sha256=sha(pcm))
            rec=dict(schema="kws-v7-crossed-generation-receipt-v1",candidate=candidate,mode=MODE,id=ident,
                source_group_id=row["source_group_id"],speaker_id=row["speaker_id"],
                renderer_revision_sha256=row["renderer_revision_sha256"],source_original_wav_sha256=sha(wav),
                wav_sha256=sha(wav),pcm_sha256=sha(pcm),generation_status="success",normalization_id="fixture-identity")
            write(root,f"generation/{ident}.json",rec)
            row["generation_receipt_sha256"]=sha((root/f"generation/{ident}.json").read_bytes())
            rows.append(row)
    assert len(rows)==68
    plan=dict(schema=PLAN_SCHEMA,candidate=candidate,mode=MODE,window_samples=N,reviewer_ids=reviewers,rows=rows)
    write(root,"PLAN.json",plan);ph=sha((root/"PLAN.json").read_bytes())
    for n,reviewer in zip(("A","B"),reviewers):
        review_rows=[dict(id=r["id"],pcm_sha256=r["pcm_sha256"],wav_sha256=r["wav_sha256"],
            heard_phones=expected_phones(candidate,r["quadrant"]),heard_stress=expected_stress(candidate,r["quadrant"]),
            whole_phrase_verified=True,stress_verified=True,uncertain=False) for r in rows]
        random.Random(123 if n=="A" else 321).shuffle(review_rows)
        write(root,f"REVIEW-{n}.json",dict(schema=REVIEW_SCHEMA,candidate=candidate,mode=MODE,
            reviewer_id=reviewer,order_id=f"fixture-order-{n}",source_plan_sha256=ph,
            open_blind_review_attested=True,rows=review_rows))
    return inventory(root,candidate)

def prepare(root,candidate,pins):
    return prepare_packet(root,candidate=candidate,expected_files_sha256=pins[0],
                          expected_plan_sha256=pins[1],mode=MODE)

def bind(packets):
    pins={}
    for c,p in packets.items():
        pins[c]={k:p.snapshot_info[k] for k in ("snapshot_sha256","manifest_sha256","source_plan_sha256","source_packet_files_manifest_sha256")}
        pins[c]["qualification_sha256"]=sha(p.qualification_raw)
    return canonical(dict(schema="kws-v7-prefix-tail-registration-v1",enabled=True,status="REVIEWED_QUARTETS_BOUND",
        scope="research-only",promotion_allowed=False,logical_updates=96,row_presentations=384,
        arms=["baseline","auxiliary"],candidates=pins))

def refresh_review_plan_pin(root):
    ph=sha((root/"PLAN.json").read_bytes())
    for n in ("A","B"):
        r=readjson(root,f"REVIEW-{n}.json");r["source_plan_sha256"]=ph;write(root,f"REVIEW-{n}.json",r)

def impulses():
    x=[0]*48000
    for i,v in ((0,9000),(1023,12000),(1024,18000),(12000,-15000),(23999,9000),(47999,-12000)):
        x[i]=v
    return struct.pack("<"+"h"*len(x),*x)

def replace_fixture_view(root, candidate, rowid, original, final, norm, evidence=None):
    # Constructed non-speech fixture edits only; re-seal the fixture producer
    # artifacts. This cannot replace the independent registration pin.
    write(root,f"source/{rowid}.wav",original);wv=makewav(final)
    write(root,f"audio/{rowid}.wav",wv)
    gr=readjson(root,f"generation/{rowid}.json")
    gr.update(source_original_wav_sha256=sha(original),wav_sha256=sha(wv),
              pcm_sha256=sha(final),normalization_id=norm)
    if evidence is not None:gr["normalization_evidence"]=evidence
    write(root,f"generation/{rowid}.json",gr)
    plan=readjson(root,"PLAN.json");row=next(x for x in plan["rows"] if x["id"]==rowid)
    for k in ("source_original_wav_sha256","wav_sha256","pcm_sha256"):row[k]=gr[k]
    row["generation_receipt_sha256"]=sha((root/f"generation/{rowid}.json").read_bytes())
    write(root,"PLAN.json",plan)
    for n in ("A","B"):
        r=readjson(root,f"REVIEW-{n}.json")
        r["source_plan_sha256"]=sha((root/"PLAN.json").read_bytes())
        item=next(x for x in r["rows"] if x["id"]==rowid)
        item.update(wav_sha256=sha(wv),pcm_sha256=sha(final))
        write(root,f"REVIEW-{n}.json",r)
    return inventory(root,candidate)

class PacketTests(unittest.TestCase):
    def setUp(self):
        t=tempfile.TemporaryDirectory();self.addCleanup(t.cleanup);self.root=Path(t.name)
        self.m=self.root/"MERO";self.v=self.root/"VOSEN";self.mp=packet(self.m,"MERO")
    def build_pair(self):
        vp=packet(self.v,"VOSEN")
        return self.m,self.v,bind({"MERO":prepare(self.m,"MERO",self.mp),"VOSEN":prepare(self.v,"VOSEN",vp)})
    def verify(self,root,c,reg):
        return verify_registered_packet(root,candidate=c,registration_raw=reg,expected_registration_sha256=sha(reg),mode=MODE)
    def test_two_real_byte_packets_to_two_schedules(self):
        a,b,r=self.build_pair()
        results=[self.verify(a,"MERO",r),self.verify(b,"VOSEN",r)]
        for result in results:
            p=result["packet"];sch=result["schedule"]
            self.assertEqual((len(result["train_ids"]),len(result["development_ids"]),len(result["cross_wake_ids"])),(48,16,4))
            self.assertEqual(len(p.pcm_by_id),68)
            self.assertEqual(set(result["train_pcm"]),set(result["train_ids"]))
            self.assertEqual(set(result["development_pcm"]),set(result["development_ids"]))
            self.assertEqual(set(result["cross_wake_pcm"]),set(result["cross_wake_ids"]))
            with self.assertRaises(TypeError):result["train_pcm"]["extra"]=b"no"
            self.assertEqual(sum(len(v) for v in p.pcm_by_id.values()),68*N*2)
            self.assertEqual(len(sch["steps"]),96)
            self.assertEqual(sum(len(q["members"]) for q in sch["steps"]),384)
            self.assertTrue(all(sha(p.pcm_by_id[m["id"]])==m["pcm_sha256"] for q in sch["steps"] for m in q["members"]))
            self.assertFalse(result["optimizer_authority"]);self.assertFalse(result["promotion_allowed"])
            self.assertEqual(p.mode,MODE)
            self.assertEqual(sch["arm_schedule_sha256"]["baseline"],sch["arm_schedule_sha256"]["auxiliary"])
        self.assertNotEqual(results[0]["packet"].snapshot_raw,results[1]["packet"].snapshot_raw)
        self.assertTrue({sha(x) for x in results[0]["packet"].pcm_by_id.values()}.isdisjoint({sha(x) for x in results[1]["packet"].pcm_by_id.values()}))
    def test_disabled_registration_before_root_access(self):
        reg=canonical(dict(schema="kws-v7-prefix-tail-registration-v1",enabled=False))
        with self.assertRaisesRegex(ValueError,"NOT_BOUND"):self.verify(self.root/"absent","MERO",reg)
    def test_external_registration_hash_mismatch_before_root_access(self):
        with self.assertRaisesRegex(ValueError,"REGISTRATION_PIN"):
            verify_registered_packet(self.root/"absent",candidate="MERO",registration_raw=b"{}",expected_registration_sha256="a"*64,mode=MODE)
    def test_files_pin_mismatch(self):
        p=self.m/"FILES.json";p.write_bytes(p.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError,"EXTERNAL_FILES_PIN"):prepare(self.m,"MERO",self.mp)
    def test_source_plan_pin_mismatch(self):
        with self.assertRaisesRegex(ValueError,"EXTERNAL_PLAN_PIN"):
            prepare(self.m,"MERO",(self.mp[0],"a"*64))
    def test_actual_waveform_tamper(self):
        p=self.m/"audio/R0-0-HT.wav";data=p.read_bytes();p.write_bytes(data[:-1]+bytes([data[-1]^1]))
        with self.assertRaisesRegex(ValueError,"PACKET_BYTES"):prepare(self.m,"MERO",self.mp)
    def test_original_waveform_tamper(self):
        p=self.m/"source/R0-0-HT.wav";data=p.read_bytes();p.write_bytes(data[:-1]+bytes([data[-1]^1]))
        with self.assertRaisesRegex(ValueError,"PACKET_BYTES"):prepare(self.m,"MERO",self.mp)
    def test_generation_receipt_tamper(self):
        p=self.m/"generation/R0-0-HT.json";p.write_bytes(p.read_bytes()+b" ")
        with self.assertRaisesRegex(ValueError,"PACKET_SIZE"):prepare(self.m,"MERO",self.mp)
    def test_extra_audio_never_opened(self):
        (self.m/"audio/locked-extra.wav").write_bytes(b"DO NOT OPEN")
        with self.assertRaisesRegex(ValueError,"NO_EXTRA_OR_LINK"):prepare(self.m,"MERO",self.mp)
    def test_symlink_not_followed(self):
        p=self.m/"audio/R0-0-HT.wav";p.unlink();p.symlink_to(self.m/"source/R0-0-HT.wav")
        with self.assertRaisesRegex(ValueError,"NO_EXTRA_OR_LINK"):prepare(self.m,"MERO",self.mp)
    def test_unreviewed_or_wrong_phone_never_admitted(self):
        for field,value in (("uncertain",True),("heard_phones",["h","eɪ"]),("heard_stress",[1]),
                            ("whole_phrase_verified",False),("stress_verified",False),("pcm_sha256","a"*64)):
            r=readjson(self.m,"REVIEW-B.json");original=copy.deepcopy(r);r["rows"][0][field]=value
            write(self.m,"REVIEW-B.json",r)
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,"COMPLETE_PHRASE"):
                prepare(self.m,"MERO",inventory(self.m,"MERO"))
            write(self.m,"REVIEW-B.json",original)
    def test_missing_review(self):
        r=readjson(self.m,"REVIEW-A.json");r["rows"].pop();write(self.m,"REVIEW-A.json",r)
        with self.assertRaisesRegex(ValueError,"REVIEW_EXACT_ROSTER"):
            prepare(self.m,"MERO",inventory(self.m,"MERO"))
    def test_reviewer_order_must_differ(self):
        a=readjson(self.m,"REVIEW-A.json");b=readjson(self.m,"REVIEW-B.json")
        b["order_id"]=a["order_id"];write(self.m,"REVIEW-B.json",b)
        with self.assertRaisesRegex(ValueError,"REVIEW_RECEIPT_BINDING"):prepare(self.m,"MERO",inventory(self.m,"MERO"))
    def test_distinct_order_ids_cannot_hide_same_review_order(self):
        a=readjson(self.m,"REVIEW-A.json");b=readjson(self.m,"REVIEW-B.json")
        b["rows"]=a["rows"];write(self.m,"REVIEW-B.json",b)
        with self.assertRaisesRegex(ValueError,"REVIEW_ACTUAL_ORDER_DISTINCT"):
            prepare(self.m,"MERO",inventory(self.m,"MERO"))
    def test_identity_view_requires_real_pcm_equality(self):
        # Valid different WAV with fully updated input hashes, generation
        # receipt and review-plan binding cannot pretend identity conversion.
        rowid="R0-0-HT";original=makewav(struct.pack("<"+"h"*N,*([22]*N)))
        write(self.m,f"source/{rowid}.wav",original)
        gr=readjson(self.m,f"generation/{rowid}.json")
        gr["source_original_wav_sha256"]=sha(original);write(self.m,f"generation/{rowid}.json",gr)
        plan=readjson(self.m,"PLAN.json");row=next(x for x in plan["rows"] if x["id"]==rowid)
        row["source_original_wav_sha256"]=sha(original)
        row["generation_receipt_sha256"]=sha((self.m/f"generation/{rowid}.json").read_bytes())
        write(self.m,"PLAN.json",plan);refresh_review_plan_pin(self.m)
        with self.assertRaisesRegex(ValueError,"IDENTITY_NORMALIZATION_MISMATCH"):
            prepare(self.m,"MERO",inventory(self.m,"MERO"))
    def test_nonidentity_fixture_continuous_and_chunk_boundaries(self):
        raw=impulses();whole=fixture_transform(raw,48000,N)
        self.assertEqual(len(whole),2*N)
        for blocks in (1024,4097):
            pieces=[raw[i:i+2*blocks] for i in range(0,len(raw),2*blocks)]
            self.assertEqual(fixture_box3(pieces),whole)
            bad=b"".join(fixture_box3([p]) for p in pieces)
            self.assertGreater(len(bad),len(whole))
            self.assertNotEqual(bad[:len(whole)],whole)
        pins=replace_fixture_view(self.m,"MERO","R0-0-HT",makewav(raw,48000),whole,FIXTURE_ID)
        p=prepare(self.m,"MERO",pins)
        self.assertEqual(p.pcm_by_id["R0-0-HT"],whole)
        self.assertEqual(p.snapshot_info["normalization_evidence"]["R0-0-HT"]["status"],
                         "FIXTURE_TRANSFORM_RECOMPUTED")
    def test_right_length_wrong_phase_rejected_even_with_reviewed_hashes(self):
        raw=impulses();whole=fixture_transform(raw,48000,N)
        pieces=[raw[i:i+2048] for i in range(0,len(raw),2048)]
        bad=b"".join(fixture_box3([p]) for p in pieces)[:len(whole)]
        self.assertEqual(len(bad),len(whole));self.assertNotEqual(bad,whole)
        pins=replace_fixture_view(self.m,"MERO","R0-0-HT",makewav(raw,48000),bad,FIXTURE_ID)
        with self.assertRaisesRegex(ValueError,"FIXTURE_TRANSFORM_MISMATCH"):
            prepare(self.m,"MERO",pins)
    def test_production_normalization_cannot_run_without_trusted_runtime(self):
        raw=impulses();whole=fixture_transform(raw,48000,N)
        pins=replace_fixture_view(self.m,"MERO","R0-0-HT",makewav(raw,48000),whole,FFMPEG_ID,
                                  {"untrusted_claim":"fixture-only"})
        with self.assertRaisesRegex(ValueError,"TRUSTED_NORMALIZER_REQUIRED"):
            prepare(self.m,"MERO",pins)
    def test_wrong_runtime_binary_rejected_before_any_execution(self):
        # A non-executable fixture file is enough to prove no version/decoder
        # invocation occurs on a mismatched pin. No actual program is launched.
        wrong=self.root/"not-a-normalizer";wrong.write_bytes(b"fixture-not-an-executable")
        trusted={"binary_sha256":"a"*64,"version_stdout_sha256":"b"*64,"profile_sha256":PROFILE_SHA}
        with patch("normalization.subprocess.run") as run:
            with self.assertRaisesRegex(ValueError,"NORMALIZER_BINARY_PIN_MISMATCH"):
                ffmpeg_recompute(makewav(impulses(),48000),input_samples=48000,input_rate=48000,
                    window_samples=N,path=str(wrong),trusted_runtime=trusted)
            run.assert_not_called()
    def test_lineage_overlap_even_with_different_speakers(self):
        p=readjson(self.m,"PLAN.json")
        for row in p["rows"]:
            if row["source_group_id"]=="G7":row["speaker_ancestor_ids"]=["fixture-lineage-0"]
        write(self.m,"PLAN.json",p);refresh_review_plan_pin(self.m)
        with self.assertRaisesRegex(ValueError,"SOURCE_ANCESTRY_OVERLAP"):prepare(self.m,"MERO",inventory(self.m,"MERO"))
    def test_dev_32_rows_rejected_before_new_audio_read(self):
        p=readjson(self.m,"PLAN.json")
        extras=[]
        for group in ("G6","G7"):
            template=[x for x in p["rows"] if x["match_group_id"]==group+"-0"]
            for j in (2,3):
                for row in template:
                    x=copy.deepcopy(row);x["id"]=group+"-extra-"+str(j)+"-"+row["quadrant"]
                    x["match_group_id"]=group+"-"+str(j)
                    for key in ("wav_sha256","pcm_sha256","source_original_wav_sha256","generation_receipt_sha256"):
                        x[key]=sha((x["id"]+key).encode())
                    extras.append(x)
        p["rows"].extend(extras);write(self.m,"PLAN.json",p);refresh_review_plan_pin(self.m)
        # There are deliberately no added WAVs, so only structural budget
        # validation can raise this error, before reading any new audio.
        with self.assertRaisesRegex(ValueError,"FIXED_MATCHED_DEV_ROSTER"):
            prepare(self.m,"MERO",inventory(self.m,"MERO"))
    def test_cross_wake_cannot_enter_train(self):
        p=readjson(self.m,"PLAN.json");row=next(x for x in p["rows"] if x["quadrant"]=="CROSS_WAKE")
        row["split"]="train";write(self.m,"PLAN.json",p);refresh_review_plan_pin(self.m)
        with self.assertRaises(ValueError):prepare(self.m,"MERO",inventory(self.m,"MERO"))
    def test_wrong_candidate(self):
        with self.assertRaisesRegex(ValueError,"PACKET_INVENTORY_SCHEMA"):prepare(self.m,"VOSEN",self.mp)
    def test_cross_wake_missing_even_if_rehashed(self):
        p=readjson(self.m,"PLAN.json")
        row=next(x for x in p["rows"] if x["quadrant"]=="CROSS_WAKE")
        # Add duplicate quadrant into ordinary quartet rather than read any audio.
        row["quadrant"]="HT";row["match_group_id"]="G6-0"
        write(self.m,"PLAN.json",p);refresh_review_plan_pin(self.m)
        with self.assertRaises(ValueError):prepare(self.m,"MERO",inventory(self.m,"MERO"))
    def test_pin_mismatch_even_after_new_preparation(self):
        a,b,r=self.build_pair()
        review=readjson(a,"REVIEW-A.json");review["order_id"]="fixture-new-order";write(a,"REVIEW-A.json",review)
        inventory(a,"MERO")
        with self.assertRaisesRegex(ValueError,"EXTERNAL_FILES_PIN"):self.verify(a,"MERO",r)
    def test_fixture_scope_cannot_be_silently_reinterpreted(self):
        with self.assertRaisesRegex(ValueError,"PACKET_INVENTORY_SCHEMA"):
            prepare_packet(self.m,candidate="MERO",expected_files_sha256=self.mp[0],expected_plan_sha256=self.mp[1],mode="research-only")

if __name__=="__main__":unittest.main(verbosity=2)
