"""Assemble an actual formal96 native/observer packet and run byte admission.

No generation, scoring model, optimizer, source-run identifier fabrication or
training-plan update occurs here. --source-run must describe the real protected
data-repository artifact job that preserves the locally acquired source bytes.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys
import wave

import english_kws_v7_r13_bridge as bridge
import english_kws_v7_final_ipa as ipa

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/"training"))
sys.path.insert(0,str(ROOT/"automation"))
import english_kws_dual_track_v7_silver as silver
import english_kws_dual_track_v7_train as trainer
import english_kws_dual_track_v7_admit as admission

MODE="research-uint32-seed-native-token-plan"


def build(a):
    source,g1=bridge.source_registration(a)
    a.prior_gate=[a.evaluations/role/"GATE.json" for role in bridge.PRIOR["formal96"]]
    formal=a.evaluations/"formal96"
    evidence=bridge.read(formal/"FINAL_IPA_EVIDENCE.json")
    design=bridge.read(formal/"DESIGN.json");bridge.source_contract().validate(design)
    plan=bridge.read(a.native/"PLAN.json");seal=bridge.read(a.native/"SEALED.json")
    bridge.previous_gates(a,source,g1,"formal96",(plan,seal))
    registered=source["preregistered"]["formal96"]
    bridge.need(bridge.sha(formal/"DESIGN.json")==registered["design_sha256"]
                and bridge.sha(a.native/"PLAN.json")==registered["native_plan_sha256"]
                and bridge.sha(a.native/"SEALED.json")==source["native_acquisitions"]["formal96"]["seal_sha256"],
                "registered formal source bytes")
    probe=a.kit/"source/input-probe"
    bridge.need(bridge.sha(probe/"voxcpm_native_journal.py")==bridge.JOURNAL_SHA
                and bridge.sha(probe/"verify.py")==bridge.PROBE_SHA,"native verifier bytes")
    journal=bridge.module(probe/"voxcpm_native_journal.py","r13_packet_native");journal.PROBE=probe
    observed={r["id"]:r["pcm_sha256"] for r in evidence["rows"]}
    binding=journal.verify_batch(a.native,design,observed,source)
    bridge.need(evidence["native_acquisition"]==binding and binding["gguf_sha256"]==bridge.NATIVE_GGUF_SHA,
                "actual formal96 acquired bytes")
    run=bridge.read(a.source_run)
    bridge.need(set(run)=={"repository","run_id","commit","parent","attempt"}
                and run["repository"]=="jiying2007/kws-data" and str(run["run_id"]).isdigit()
                and all(re.fullmatch("[a-f0-9]{40}",run[k]) for k in ("commit","parent"))
                and run["attempt"]==1,"real source artifact run identity required")
    groups=[]
    for family,s in plan["sources"].items():
        parents=sorted(i for i,m in plan["mothers"].items() if m["voice_family"]==family)
        groups.append(dict(source_group_id=s["source_group_id"],source_speaker_id=s["source_speaker_id"],
            source_speaker_index=s["source_speaker_index"],voice_family=family,role=s["role"],
            lineage=dict(reference_origin="synthetic",reference_pcm_sha256=s["pcm_sha256"],
                         engine_package_sha256=s["engine_package_sha256"],parent_ids=parents,rights_ref=s["rights_ref"])))
    groups.sort(key=lambda g:g["source_speaker_index"])
    lineage=ipa.digest(groups);by_family={g["voice_family"]:g for g in groups}
    gates={"scorer_blind":bridge.read(a.entry/"GATE.json"),
           **{role:bridge.read(path) for role,path in zip(bridge.PRIOR["formal96"],a.prior_gate,strict=True)}}
    registration=dict(**g1,gates={role:ipa.digest(value) for role,value in gates.items()},
        native_acquisition={role:dict(plan_sha256=source["preregistered"][role]["native_plan_sha256"],
                                      seal_sha256=source["native_acquisitions"][role]["seal_sha256"]) for role in ipa.NATIVE_SIZES},
        formal_batch_id=evidence["batch_id"],formal_evidence_sha256=ipa.digest(evidence),
        model_gguf_sha256=bridge.NATIVE_GGUF_SHA,source_lineage_sha256=lineage)
    ipa.verify_gates(gates,registration)
    bundle=copy.deepcopy(trainer.load_plan()["source_bundle"])
    bundle.update(status="BOUND",source_plan_sha256=a.source_registration_sha256,source_run=run,
                  donor_reference=lineage,runtime_mode=MODE,tts_binary_sha256=bridge.NATIVE_BINARY_SHA,
                  model_gguf_sha256=bridge.NATIVE_GGUF_SHA)
    a.output.mkdir(mode=0o700,exist_ok=False)
    (a.output/"gates").mkdir();g1_path=a.output/ipa.g1_directory(g1);g1_path.mkdir(parents=True)
    for name in ipa.g1_files(g1):shutil.copyfile(a.entry/name,g1_path/name)
    if ipa.scoring_generation(g1)=="r17":
        score_path=a.output/"scoring/r17";score_path.mkdir(parents=True)
        for name in ipa.R17_SCORING_FILES:shutil.copyfile(formal/name,score_path/name)
    elif ipa.scoring_generation(g1)=="r35":
        import r35_g2
        score_path=a.output/"scoring/r35";score_path.mkdir(parents=True)
        for name in r35_g2.SCORING_FILES:shutil.copyfile(formal/name,score_path/name)
    for role,path in [("scorer_blind",a.entry/"GATE.json"),*zip(bridge.PRIOR["formal96"],a.prior_gate,strict=True)]:
        shutil.copyfile(path,a.output/"gates"/(role+".json"))
    shutil.copyfile(formal/"FINAL_IPA_EVIDENCE.json",a.output/"FINAL_IPA_EVIDENCE.json")
    shutil.copytree(formal/"native/formal96",a.output/"native/formal96")
    shutil.copytree(a.stage/"observations",a.output/"observations")
    (a.output/"bases").mkdir()
    rows=[];copied=set()
    for intent in design["rows"]:
        i,parent,cell=intent["id"],intent["parent_id"],intent["cell_id"]
        group=by_family[intent["voice_family"]]
        text,label,kind,raw_ipa,scale,labels=silver.EXPECTED_CELLS[cell]
        mother=plan["mothers"][parent];folder=a.native/"mothers"/parent
        native_return=bridge.read(folder/"returned.json")
        bridge.need(native_return["attempts"]==1 and native_return["returncode"]==0,"actual first native return")
        log=(folder/"stderr").read_bytes();native=journal.native_record(log)
        if parent not in copied:
            copied.add(parent)
            shutil.copyfile(folder/"mother.wav",a.output/"bases"/(parent+".wav"))
            shutil.copyfile(folder/"stderr",a.output/"bases"/(parent+".stderr"))
            shutil.copyfile(folder/"returned.json",a.output/"bases"/(parent+".original-returned.json"))
            def line(prefix):
                result=[r.decode() for r in log.splitlines() if r.startswith(prefix)]
                bridge.need(len(result)==1,"one actual native journal line")
                return result[0]
            token_line=line(b"V7_TOKEN_INPUT ");tokens=json.loads(token_line[len("V7_TOKEN_INPUT "):])
            receipt=dict(base_id=parent,donor_id=group["source_group_id"],donor_role=group["role"],requested_text=text,
                base_wav_sha256=bridge.sha(folder/"mother.wav"),base_wav_bytes=(folder/"mother.wav").stat().st_size,
                native_attempts=1,native_returned=True,model_path_sha256=bridge.NATIVE_GGUF_SHA,
                runtime_commit=bundle["generator"]["commit"],reference_pcm_sha256=mother["prompt_pcm_sha256"],
                input_mode="spelling" if intent["condition_id"]=="OPEN_PLAIN" else "explicit",
                input_token_ids=native["target_ids"],conditioning_token_ids=native["conditioning_ids"],
                token_plan_sha256=tokens["token_plan_sha256"],runtime_mode=MODE,tts_binary_sha256=bridge.NATIVE_BINARY_SHA,
                seed=native["decode"]["seed"],native_decode_stderr_line=line(b"V7_DECODE "),
                native_token_input_stderr_line=token_line)
            bridge.write(a.output/"bases"/(parent+".returned.json"),receipt)
        wav=a.stage/"controls/blind"/(i+".wav")
        with wave.open(str(wav)) as stream:pcm=stream.readframes(stream.getnframes())
        target=a.output/"source/audio"/i;target.mkdir(parents=True)
        shutil.copyfile(wav,target/"audio-16k.wav");(target/"audio-16k.pcm").write_bytes(pcm)
        rows.append(dict(**group,id=i,cell_id=cell,requested_text=text,requested_class=label,kind=kind,
            raw_phonemes=raw_ipa,length_scale=scale,candidate_labels=labels,
            pronunciation_hypothesis="vosen-us-s-v7" if label==1 else "mero-us-eh-v7" if label==2 else "contrast-negative-v7" if kind=="contrast-negative" else "ordinary-negative-v7",
            request_sha256=ipa.digest(mother),base_id=parent,base_wav_sha256=native["mother_wav_sha256"],
            source_receipt_sha256=bridge.sha(folder/"returned.json"),actual_phonemes=None,actual_phoneme_ids=None,
            generation_status="success",pcm_path="source/audio/"+i+"/audio-16k.pcm",wav_path="source/audio/"+i+"/audio-16k.wav",
            pcm_sha256=hashlib.sha256(pcm).hexdigest(),wav_sha256=bridge.sha(wav),pcm_samples=len(pcm)//2,
            sample_rate=16000,channels=1,human_gold=False,training_allowed=False))
    prep={"runtime_mode":MODE,"upstream_tts_source_sha256":trainer.UPSTREAM_TTS_SOURCE_SHA256,
          **trainer.RUNTIME_VARIANTS[MODE],"model_gguf_sha256":bridge.NATIVE_GGUF_SHA,"tts_binary_sha256":bridge.NATIVE_BINARY_SHA,
          "model_repository":bundle["model"]["repository"],"model_revision":bundle["model"]["revision"],
          "model_files_sha256":bundle["model"]["files"],"model_license":bundle["model"]["license"],
          "quantization":bundle["model"]["quantization"],"training_allowed":False,
          "model_python_repository":bundle["model_python"]["repository"],"model_python_commit":bundle["model_python"]["commit"],
          "model_python_audio_vae_sha256":bundle["model_python"]["audio_vae_sha256"],
          "converter_script_sha256":"9be782fc1908f0d4a733005b2534f927ad1e02a0af97b5581a61cc6077a9e84c",
          "preparation_kind":"restored byte-verified CPU kit; original conversion, no reconversion in this assembly",
          "cpu_kit_archive_sha256":"a48ec08bcf9aff03ca5c146a33fce79eb66d7defaf61407750aa1175c7c92e9a"}
    for prefix,key in (("runtime","generator"),("converter","converter")):
        prep.update({prefix+"_"+k:bundle[key][k] for k in ("repository","commit","license")})
    bridge.write(a.output/"MODEL_PREPARATION.json",prep)
    recipe=bridge.sha(__file__)
    corpus=dict(schema=silver.CORPUS_SCHEMA,recipe_sha256=recipe,preflight_sha256=bridge.sha(a.native/"GENERATION.json"),
        declared_count=96,valid_count=96,source_groups=groups,rows=rows,model_preparation_sha256=bridge.sha(a.output/"MODEL_PREPARATION.json"),
        runtime_mode=MODE,tts_binary_sha256=bridge.NATIVE_BINARY_SHA,model_gguf_sha256=bridge.NATIVE_GGUF_SHA,
        source_plan_sha256=a.source_registration_sha256,run=run,candidate_ids=["hey-vosen-v7","hey-mero-v7"],observers=list(ipa.PROVIDERS),
        training_allowed=False,human_gold=False,independent_human_speaker_identity_claimed=False,calibration_locked_reference_bytes_opened=False,
        generation_environment="local offline CPU with sealed first native returns",
        **{k:bundle[k] for k in ("generator","converter","model_python","model","donor_reference")})
    execution=dict(execution_stage="G2_SOURCE_GENERATION_AND_BLIND_OBSERVATION_ONLY",source_count=96,
        candidate_ids=corpus["candidate_ids"],observer_providers=list(ipa.PROVIDERS),source_role_counts={"train":6,"development":2},
        positive_min_samples=6400,positive_max_samples=28672,source_plan_sha256=a.source_registration_sha256,
        recipe_sha256=recipe,training_allowed=False,promotion_allowed=False,new_kws_calls=0,optimizer_updates=0,
        source_bundle=bundle,final_ipa=registration)
    bridge.write(a.output/"CORPUS_MANIFEST.json",corpus);bridge.write(a.output/"EXECUTION_PLAN.json",execution)
    files=[dict(path=p.relative_to(a.output).as_posix(),bytes=p.stat().st_size,sha256=bridge.sha(p))
           for p in sorted(a.output.rglob("*")) if p.is_file()]
    bridge.write(a.output/"FILES.json",dict(schema="english-kws-dual-track-v7-files-v1",files=files))
    result=admission.run(a.output,a.admission,a.snapshots,registration_sha256=ipa.digest(registration))
    # The final plan qualifies each candidate independently. The summary's
    # data_admitted field still reports whether both candidates are ready.
    return 0 if any(value["training_snapshot_allowed"] for value in result["candidate_manifests"].values()) else 2


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ("entry","source-registration","repo","evaluations","native","kit","stage","source-run","output","admission","snapshots"):
        parser.add_argument("--"+name,type=Path,required=True)
    for name in ("source-registration-sha256","source-registration-ref"):parser.add_argument("--"+name,required=True)
    return build(parser.parse_args())


if __name__=="__main__":raise SystemExit(main())
