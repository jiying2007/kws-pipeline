"""Prepare silent 8/22/32/96 native plans from the eight authenticated synthetic references.

Preparation performs tokenization and hashes only. Its draft registration cannot
authorize generation; bind-entry requires an exact admitted intake, and the producer
also requires the resulting registration on protected data main.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import shutil
import sys

import english_kws_v7_r13_bridge as bridge
import english_kws_v7_final_ipa as ipa

TRAIN=("af_bella","af_sarah","am_michael","am_puck","af_nicole","am_fenrir")
DEV=("af_aoede","am_echo")
RESEARCH=("af_bella","af_aoede")
CONFIRMATION=("af_sarah","am_echo")
DONOR_ARCHIVE="8b86b46759f6f2bd084cd37e1c804c72058fe52ec57f6c221c912eeca96092e5"
DONOR_PACKAGE="a129dc6364a286bd6a92c396e9862459d3d3e45f2c15596ed5a94dcee5789efd"
DONOR_MODEL="496dba118d1a58f5f3db2efc88dbdc216e0483fc89fe6e47ee1f2c53f18ad1e4"
OBSERVER_LAUNCHER="651cd68632799b4f785f70c97317b19ab01a456bbeae21859526dd5005321635"
OPEN={"OPEN_HEY":["heɪfoʊldmæps"],"OPEN_PLAIN":["bɪɡblutɛnt"],
      "HEY":["heɪ"],"PARTIAL":["heɪmɛ","heɪvoʊ"]}
OPEN_TEXT={"OPEN_HEY":"Hey fold maps.","OPEN_PLAIN":"Big blue tent.","HEY":"Hey."}
MODE="research-uint32-seed-native-token-plan"


def ident(*parts):return ipa.digest(list(parts))[:32]
def seed(*parts):return int(ipa.digest(["native-seed",*parts])[:8],16)


def prepare(a):
    scorer=getattr(a,"scorer_sha256",ipa.R13_SCORER_SHA256)
    generation=ipa.scorer_generation(scorer)
    refs=bridge.read(a.references/"SOURCES.json")
    bridge.need(refs["original_donor_archive_sha256"]==DONOR_ARCHIVE
                and refs["original_train_dev_roles_preserved"] is True,"original synthetic reference provenance")
    by_preset={r["preset_id"]:r for r in refs["rows"]}
    bridge.need(set(by_preset)==set(TRAIN+DEV) and all(r["origin"]=="synthetic" for r in by_preset.values())
                and all(by_preset[p]["role"]==("train" if p in TRAIN else "development") for p in by_preset),
                "exact original synthetic TRAIN6/DEV2 references")
    probe=a.kit/"source/input-probe"
    bridge.need(bridge.sha(probe/"voxcpm_native_journal.py")==bridge.JOURNAL_SHA
                and bridge.sha(probe/"verify.py")==bridge.PROBE_SHA,"original input verifier")
    journal=bridge.module(probe/"voxcpm_native_journal.py","r13_prepare_journal");journal.PROBE=probe
    encoder=journal.original_encoder(a.kit/"source/tokenizer")
    binary=a.kit/"journaled/bin/voxcpm_tts";model=a.kit/"model/VoxCPM1.5-Q8_0-AudioVAE-F16.gguf"
    bridge.need(bridge.sha(binary)==bridge.NATIVE_BINARY_SHA and bridge.sha(model)==bridge.NATIVE_GGUF_SHA,
                "restored CPU native operands")
    ffmpeg=Path(shutil.which("ffmpeg")).resolve()
    runtime=dict(backend="cpu",threads=2,cfg_value=2.0,inference_timesteps=10,
        binary_sha256=bridge.NATIVE_BINARY_SHA,gguf_sha256=bridge.NATIVE_GGUF_SHA,
        input_patch_sha256=bridge.sha(probe/"research-input.patch"),acquisition_patch_sha256=bridge.sha(probe/"native-acquisition.patch"),
        token_plan_patch_sha256=bridge.sha(a.kit/"source/token-plan.patch"),ffmpeg_sha256=bridge.sha(ffmpeg),
        runtime_mode=MODE,libraries={p.name:bridge.sha(p) for p in sorted((a.kit/"journaled/lib").iterdir())},
        cap_rule="min(6 * target_tokens + 10, 2000)",retry_badcase=False,normalization=False)
    source_registry={}
    for preset in TRAIN+DEV:
        r=by_preset[preset];path=a.references/"references"/(r["wav_sha256"]+".wav")
        bridge.need(bridge.sha(path)==r["wav_sha256"] and journal.sha(journal.pcm16(path.read_bytes())[1])==r["pcm_sha256"],
                    "authenticated synthetic reference bytes")
        source_registry[preset]=dict(origin="synthetic",role=r["role"],source_group_id=r["source_group_id"],
            source_speaker_id=r["source_speaker_id"],source_speaker_index=(TRAIN+DEV).index(preset),
            wav_sha256=r["wav_sha256"],pcm_sha256=r["pcm_sha256"],prompt_text=r["reference_text"],
            engine_package_sha256=DONOR_PACKAGE,engine_model_sha256=DONOR_MODEL,
            rights_ref="hexgrad/Kokoro-82M@f3ff3571791e39611d31c381e3a41a3af07b4987; Apache-2.0 model/code; synthetic preset; research-only",
            donor_artifact_sha256=DONOR_ARCHIVE,human_gold=False)
    a.output.mkdir(exist_ok=False,mode=0o700)
    registered={};contract=bridge.source_contract();all_mothers=set()
    for role in bridge.PRIOR:
        folder=a.output/role;native=folder/"native";native.mkdir(parents=True)
        shutil.copytree(a.kit/"source/tokenizer",native/"tokenizer")
        (native/"references").mkdir();(native/"inputs").mkdir()
        presets=TRAIN+DEV if role=="formal96" else CONFIRMATION if role=="voxcpm_confirmation" else RESEARCH
        sources={p:source_registry[p] for p in presets}
        for source in sources.values():
            name=source["wav_sha256"]+".wav";shutil.copyfile(a.references/"references"/name,native/"references"/name)
        batch=a.batch_prefix+"-"+role
        design=dict(schema="kws-final-ipa-design-v1",role=role,batch_id=batch,protocol_sha256=ipa.REGISTRY_SHA256,
                    open_phones=contract.protocol["formal_open"] if role=="formal96" else OPEN,rows=[])
        plan=dict(schema="voxcpm-native-plan-v1",role=role,batch_id=batch,runtime=runtime,sources=sources,mothers={},rows={})
        def add(preset,label,arm="explicit",speed="normal",variant="1",cell=None):
            source=sources[preset]
            mother_label=label
            partial=None;crop=None
            if label=="PARTIAL":
                partial="MERO" if preset==CONFIRMATION[0] else "VOSEN";mother_label=partial;crop=[0,6400]
            if mother_label in journal.NAMES:
                spelling,phones=journal.NAMES[mother_label]
                text="Hey "+spelling+"." if arm=="spelling" else "{HH EY1} {"+phones+"}."
            else:text={**OPEN_TEXT,"HELLO_THERE":"Hello there.","GOOD_MORNING":"Good morning."}[label]
            # Target spelling/explicit arms share a seed. Both Bosen phoneme
            # readings share the sole Bosen spelling control's registered seed.
            base_label="BOSEN_S" if role=="voxcpm_nears" and label=="BOSEN_Z" else label
            native_seed=seed(a.batch_prefix,role,preset,base_label,variant)
            parent=ident(a.batch_prefix,role,preset,label,arm,variant)
            row_id=ident(a.batch_prefix,role,preset,label,arm,speed,variant,"row")
            if parent not in plan["mothers"]:
                bridge.need(parent not in all_mothers,"cross-role mother reuse")
                all_mothers.add(parent)
                ids=dict(target_ids=encoder(text),conditioning_ids=encoder(source["prompt_text"]+text)+[101])
                bridge.write(native/"inputs"/(parent+".json"),ids)
                plan["mothers"][parent]=dict(voice_family=preset,input_text=text,prompt_text=source["prompt_text"],
                    seed=native_seed,reference_wav_sha256=source["wav_sha256"],prompt_pcm_sha256=source["pcm_sha256"],
                    **ids,token_plan_sha256=bridge.sha(native/"inputs"/(parent+".json")),
                    max_frames=min(6*len(ids["target_ids"])+10,2000))
            row=dict(id=row_id,parent_id=parent,engine="VoxCPM1.5-Q8_0",voice_family=preset,
                condition_id="OPEN_PLAIN" if label in ("HELLO_THERE","GOOD_MORNING") else label,
                arm=arm,seed=native_seed,input_text=text,prompt_text=source["prompt_text"],
                reference_wav_sha256=source["wav_sha256"],speed=speed)
            if partial:row.update(partial_family=partial,crop_16k=crop,truncation="preregistered first 6400 samples at 16k after native full mother")
            if role=="formal96":row.update(role=source["role"],source_group_id=source["source_group_id"],cell_id=cell)
            design["rows"].append(row)
            plan["rows"][row_id]=dict(parent_id=parent,speed=speed,**({"crop_16k":crop} if crop else {}))
            journal.validate_source(row,plan["mothers"][parent],speed,crop)
        for preset in sources:
            if role in ("voxcpm_targets","voxcpm_nears"):
                names=sorted(ipa.TARGETS if role=="voxcpm_targets" else ipa.NAMED-ipa.TARGETS)
                for label in names:
                    for arm in ("spelling","explicit"):
                        if label=="BOSEN_Z" and arm=="spelling":continue
                        add(preset,label,arm)
            elif role=="voxcpm_confirmation":
                for label in sorted(ipa.NAMED):
                    for speed in (("slow","normal","fast") if label in ipa.TARGETS else ("normal",)):
                        add(preset,label,speed=speed,variant=speed)
                for label in OPEN:add(preset,label,arm="explicit" if label=="PARTIAL" else "spelling")
            else:
                for label in ("MERO","VOSEN"):
                    for speed in ("slow","normal","fast"):
                        add(preset,label,speed=speed,variant="1" if speed=="normal" else "2",cell=label.lower()+"-"+speed)
                for label in ("BOSEN_S","BOSEN_Z","MEMO","NERO"):
                    add(preset,label,cell=label.lower().replace("_","-"))
                for label,cell in (("HELLO_THERE","hello"),("GOOD_MORNING","morning")):
                    add(preset,label,arm="spelling",cell=cell)
        contract.validate(design)
        bridge.need((len(plan["mothers"]),len(plan["rows"]))==ipa.NATIVE_SIZES[role],"exact native denominator")
        bridge.write(folder/"DESIGN.json",design);plan["design_sha256"]=bridge.sha(folder/"DESIGN.json")
        bridge.write(native/"PLAN.json",plan)
        registered[role]=dict(batch_id=batch,planned=len(plan["rows"]),mothers=len(plan["mothers"]),
                             design_sha256=plan["design_sha256"],native_plan_sha256=bridge.sha(native/"PLAN.json"))
    draft=dict(schema="kws-"+generation+"-final-ipa-source-registration-draft-v1",protocol_sha256=ipa.REGISTRY_SHA256,
        scoring_protocol_sha256=None,scorer_sha256=scorer,
        worker_sha256=ipa.R13_WORKER_SHA256,generator_sha256=bridge.sha(bridge.__file__),
        observer_launcher_sha256=OBSERVER_LAUNCHER,model_gguf_sha256=bridge.NATIVE_GGUF_SHA,
        runtime_mode=MODE,tts_binary_sha256=bridge.NATIVE_BINARY_SHA,preregistered=registered,
        native_acquisitions={},completed_gates={},g1_entry_sha256=None,g1_files=None,thresholds_sha256=None,
        reference_reuse="G2 comparison uses bella TRAIN and aoede DEV; independent confirmation uses sarah TRAIN and echo DEV; formal96 retains the original TRAIN6/DEV2 roles; all generated mothers are fresh",
        source_roles=dict(train=list(TRAIN),development=list(DEV)),research_references=list(RESEARCH),
        confirmation_references=list(CONFIRMATION),
        source_calls_at_preparation=0,training_authority=False)
    if generation=="r35":
        import r35_g2
        draft.update(g2_code_pins=r35_g2.code_pins(),
                     observer_launcher_sha256=bridge.sha(r35_g2.HERE/"r35_g2_observe.py"),
                     scoring_runner_sha256=bridge.sha(r35_g2.HERE/"r35_g2_run.py"))
    bridge.write(a.output/"DRAFT_SOURCE_REGISTRATION.json",draft)
    print(json.dumps(dict(prepared=registered,new_source_calls=0,requires="genuine G1 intake and protected-main source registration"),indent=2))


def bind_entry(a):
    registration=bridge.read(a.draft)
    generation=ipa.scorer_generation(registration["scorer_sha256"])
    bridge.need(registration["schema"]=="kws-"+generation+"-final-ipa-source-registration-draft-v1"
                and registration.get("scoring_protocol_sha256") is None,"silent draft source registration")
    g1=bridge.entry(a.entry)
    bridge.need(registration["scorer_sha256"]==g1["scorer_sha256"],"prepared scorer differs from genuine intake")
    registration.update(schema="kws-"+generation+"-final-ipa-source-registration-v1",g1_entry_sha256=bridge.sha(a.entry/"ENTRY.json"),
                        g1_files=g1["g1_files"],thresholds_sha256=g1["thresholds_sha256"],
                        scoring_protocol_sha256=g1["scoring_protocol_sha256"])
    bridge.need(registration["generator_sha256"]==bridge.sha(bridge.__file__),"prepared generator changed")
    if generation=="r35":
        import r35_g2
        r35_g2.validate_registration(registration)
    bridge.write(a.output,registration)


def bind_return(a):
    """Add actual native custody and, when present, a computed passing gate."""
    registration=bridge.read(a.registration)
    generation=ipa.scoring_generation(registration)
    bridge.need(registration["schema"]=="kws-"+generation+"-final-ipa-source-registration-v1","G1-bound source registration")
    planned=registration["preregistered"][a.role]
    bridge.need(bridge.sha(a.design)==planned["design_sha256"]
                and bridge.sha(a.native/"PLAN.json")==planned["native_plan_sha256"],"preserved preregistered plan")
    seal=bridge.read(a.native/"SEALED.json")
    seal_pin=bridge.sha(a.native/"SEALED.json")
    bridge.need(seal["plan_sha256"]==planned["native_plan_sha256"],"actual returned native seal")
    existing=registration["native_acquisitions"].get(a.role)
    bridge.need(existing is None or existing=={"seal_sha256":seal_pin},"cannot replace native acquisition")
    registration["native_acquisitions"][a.role]={"seal_sha256":seal_pin}
    probe=a.kit/"source/input-probe"
    bridge.need(bridge.sha(probe/"voxcpm_native_journal.py")==bridge.JOURNAL_SHA
                and bridge.sha(probe/"verify.py")==bridge.PROBE_SHA,"unchanged native readback")
    journal=bridge.module(probe/"voxcpm_native_journal.py","r13_register_native");journal.PROBE=probe
    binding=journal.verify_batch(a.native,bridge.read(a.design),{i:r["pcm_sha256"] for i,r in seal["rows"].items()},registration)
    bridge.need(binding["gguf_sha256"]==registration["model_gguf_sha256"],"registered actual model")
    if a.gate:
        gate=bridge.read(a.gate)
        evidence=bridge.read(a.gate.parent/"FINAL_IPA_EVIDENCE.json")
        bridge.need(a.role!="formal96" and gate.get("schema")=="kws-final-ipa-gate-v1"
                    and gate.get("role")==a.role and gate.get("passed") is True
                    and gate.get("native_acquisition")==binding and evidence.get("native_acquisition")==binding
                    and gate.get("batch_id")==planned["batch_id"] and gate.get("design_sha256")==planned["design_sha256"]
                    and gate.get("evidence_sha256")==ipa.digest(evidence)
                    and gate.get("planned_rows")==ipa.GATES[a.role] and gate.get("receipt_count")==4*ipa.GATES[a.role]
                    and all(gate.get(k)==v for k,v in ipa.scoring_identity(registration).items()),"computed original G2 gate")
        ipa.verify_gate_counts(gate);ipa.verify_r13_score_binding(gate,registration)
        if generation=="r35":
            import r35_g2
            r35_g2.verify_anonymous({name:(a.gate.parent/name).read_bytes() for name in r35_g2.SCORING_FILES},
                                    evidence,registration)
        existing=registration["completed_gates"].get(a.role)
        bridge.need(existing is None or existing==bridge.sha(a.gate),"cannot replace completed gate")
        registration["completed_gates"][a.role]=bridge.sha(a.gate)
    bridge.write(a.output,registration)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="mode",required=True)
    p=modes.add_parser("prepare")
    for name in ("kit","references","output"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--batch-prefix",required=True)
    p.add_argument("--scorer-sha256",choices=(ipa.R13_SCORER_SHA256,ipa.R17_SCORER_SHA256,ipa.r35_entry.R35_MODEL),default=ipa.R13_SCORER_SHA256)
    p=modes.add_parser("bind-entry")
    for name in ("draft","entry","output"):p.add_argument("--"+name,type=Path,required=True)
    p=modes.add_parser("bind-return")
    for name in ("registration","design","native","kit","output"):p.add_argument("--"+name,type=Path,required=True)
    p.add_argument("--role",choices=tuple(bridge.PRIOR),required=True)
    p.add_argument("--gate",type=Path)
    a=parser.parse_args()
    {"prepare":prepare,"bind-entry":bind_entry,"bind-return":bind_return}[a.mode](a)


if __name__=="__main__":main()
