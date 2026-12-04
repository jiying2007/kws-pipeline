"""Bind exact R13/R16/R17 intake and frozen scoring to the original VoxCPM experiment.

The archived legacy source contract supplies design and count rules only. Its
acoustic_features, fit_grid, decide and canonical calibration-lock reader are
never executed by this adapter. Each scorer/protocol/intake triple is explicit.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace
import wave

import english_kws_v7_final_ipa as ipa

HERE = Path(__file__).resolve().parent
CONTRACT_FILES = {
    "final_ipa_protocol.json": ipa.REGISTRY_SHA256,
    "final_ipa_evaluate.py": "4b413e23c68dc35481864f17f8fda3f7b0cde3eaa0197e75669ffb9662e4a3e5",
    "final_ipa_score.py": "03d673a9942ab079ba1c79cb47b09ff86e83fa165153d0b9f178b4fdf50eb185",
}
INTAKE_SHA = "96b9973268d39b41643045ee04b27ce01706251dc98d07b7f450093ac33f2e7e"
INTAKE_BY_PROTOCOL = {
    protocol: pins[1] for protocol, pins in ipa.SCORING_ROUNDS.items()
}
JOURNAL_SHA = "be02c60e6658d4094dd2daf03ea3b3abce16790d5e5c12fa8a34fe521e81549e"
PROBE_SHA = "d30818374c0e64ef9a7abab25c72e4e49897f5ce5c5c1414d130a4b83ee8d46e"
NATIVE_BINARY_SHA = "a3e89401818b1df498449527452b482d0ef5e3ddd4e20bbd6fc48b85b2fc74b8"
NATIVE_GGUF_SHA = "7f9666c409c406b7bc27bb6d624d51dc2e915682b0229ecf697219cb3558f673"
PRIOR = {"voxcpm_targets": (), "voxcpm_nears": ("voxcpm_targets",),
         "voxcpm_confirmation": ("voxcpm_targets", "voxcpm_nears"),
         "formal96": ("voxcpm_targets", "voxcpm_nears", "voxcpm_confirmation")}
need = ipa.require


def sha(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    def pairs(items):
        obj = {}
        for k,v in items:
            need(k not in obj, "duplicate JSON key")
            obj[k] = v
        return obj
    return json.loads(Path(path).read_bytes(), object_pairs_hook=pairs,
                      parse_constant=lambda x: (_ for _ in ()).throw(ValueError("nonfinite JSON")))


def write(path, value):
    with Path(path).open("x") as stream:
        json.dump(value, stream, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
        stream.write("\n")


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def source_contract():
    """Execute only byte-pinned pure design/count functions, never the old scorer."""
    folder = HERE / "r13_contract"
    for name,pin in CONTRACT_FILES.items():
        need(sha(folder/name) == pin, "frozen source-contract bytes " + name)
    protocol = read(folder/"final_ipa_protocol.json")
    env = dict(Counter=Counter, re=re, P=protocol, NAMED=tuple(protocol["phones"]),
               OPEN=tuple(protocol["open"]), TARGETS=tuple(sorted(ipa.TARGETS)), require=need,
               object_hash=ipa.digest, file_hash=sha)
    selected = {"final_ipa_score.py": {"normalized", "registered_strings"},
                "final_ipa_evaluate.py": {"validated_design", "gates"}}
    for name,names in selected.items():
        tree = ast.parse((folder/name).read_text())
        nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names]
        need({n.name for n in nodes} == names, "source contract function roster")
        exec(compile(ast.Module(body=nodes, type_ignores=[]), str(folder/name), "exec"), env)
        if name == "final_ipa_score.py":
            env["s"] = SimpleNamespace(REGISTRY=folder/"final_ipa_protocol.json",
                                       registered_strings=env["registered_strings"])
    return SimpleNamespace(validate=env["validated_design"], gates=env["gates"], protocol=protocol)


def public(repo, ref):
    revision, sep, name = ref.partition(":")
    need(sep and re.fullmatch("[a-f0-9]{40}", revision) and name and not name.startswith("/")
         and ".." not in name.split("/"), "fixed protected-main commit:path required")
    url = subprocess.check_output(["git", "-C", str(repo), "remote", "get-url", "origin"]).decode().strip()
    need(url in ("https://github.com/jiying2007/kws-data", "https://github.com/jiying2007/kws-data.git",
                 "git@github.com:jiying2007/kws-data.git") or
         re.fullmatch(r"https://git\.chatgpt-team\.site/(?:[^/?#]+/)*jiying2007/kws-data(?:\.git)?", url),
         "expected protected data repository")
    subprocess.run(["git", "-C", str(repo), "merge-base", "--is-ancestor", revision,
                    "refs/remotes/origin/main"], check=True)
    return subprocess.check_output(["git", "-C", str(repo), "show", ref])


def locked_formal(formal, candidate):
    identity = dict(scoring_protocol_sha256=sha(formal/"protocol.json"),
                    scorer_sha256=sha(candidate/"MODEL.json"))
    ipa.scoring_generation(identity)
    protocol = read(formal/"protocol.json")
    for folder,files in ((formal,protocol["verification_files"]), (candidate,read(candidate/"MODEL.json")["files"])):
        for name,pin in files.items():
            need(sha(folder/name) == pin, "frozen executable or model byte " + name)
    sys.path.insert(0,str(formal))
    verifier = module(formal/"verify_g1.py", "r13_frozen_verifier")
    need(verifier.component.MODEL == identity["scorer_sha256"] and verifier.HERE.resolve() == formal.resolve(),
         "loaded formal generation differs from pinned files")
    return protocol, verifier


def entry(root, expected=None):
    if expected:
        need(sha(root/"ENTRY.json") == expected, "G1 entry raw pin")
    value = read(root/"ENTRY.json")
    if value.get("schema") == "kws-r35-final-ipa-entry-v1":
        import r35_entry
        return r35_entry.entry(root, expected)
    receipt=read(root/"ADMISSION.json")
    protocol=receipt["protocol_sha256"]
    need(protocol in INTAKE_BY_PROTOCOL, "unregistered intake entry")
    registration = {"protocol_sha256": ipa.REGISTRY_SHA256,
        "scoring_protocol_sha256": protocol,
        "scorer_sha256": receipt["scorer_sha256"], "g1_files": value["files"],
        "thresholds_sha256": value["files"]["THRESHOLDS.json"]}
    generation=ipa.scoring_generation(registration)
    need(value.get("schema") == "kws-"+generation+"-final-ipa-entry-v1"
         and value.get("intake_sha256") == INTAKE_BY_PROTOCOL[protocol]
         and value.get("training_authority") is False, "R13 intake entry")
    blobs = {name:(root/name).read_bytes() for name in ipa.g1_files(registration)}
    gate = read(root/"GATE.json")
    ipa.verify_r13_g1_files(blobs,{"scorer_blind":gate},registration)
    ipa.r13_gate_shape(gate,registration)
    need(gate.get("passed") is True and gate.get("role") == "scorer_blind"
         and gate.get("planned_rows") == 144 and gate.get("receipt_count") == 576
         and all(gate.get(k)==v for k,v in ipa.scoring_identity(registration).items()), "R13 passing original G1")
    counts = gate["counts"]
    need(set(counts["own_supported"]) == ipa.NAMED and len(counts["by_engine"]) == 2
         and set(counts["target_false_accepts"]) == ipa.TARGETS
         and all(type(n) is int and n == 0 for n in counts["target_false_accepts"].values()), "G1 count roster")
    for name,total in counts["own_supported"].items():
        pieces = [c[name] for c in counts["by_engine"].values()]
        need(type(total) is int and 10 <= total <= 12 and sum(pieces) == total
             and all(type(n) is int and 4 <= n <= 6 for n in pieces), "G1 per-name/engine floor")
    return registration


def admit(a):
    """Run the exact intake once and retain its nested attempt on every outcome."""
    config = read(a.config)
    if config.get("schema") == "kws-r35-intake-config-v1":
        import r35_entry
        r35_entry.admit(a.config, a.output)
        return 0
    formal, candidate, study = (Path(config[k]) for k in ("formal", "candidate", "study"))
    locked_formal(formal,candidate)
    intake = Path(config["intake"])
    intake_pin=INTAKE_BY_PROTOCOL[sha(formal/"protocol.json")]
    need(sha(intake) == intake_pin, "unchanged registered intake executable required")
    keys = ("study", "history", "repo", "formal", "candidate", "weights", "english_weights",
            "encoder_python", "scorer_python", "thresholds", "registration_ref", "calibration_ref", "blind_result_ref")
    attempt=a.output.with_name(a.output.name+".started")
    need(not os.path.lexists(a.output) and not os.path.lexists(attempt), "preexisting G1 entry or attempt")
    attempt.mkdir(mode=0o700)
    write(attempt/"STARTED.json",dict(intake_sha256=intake_pin,protocol_sha256=sha(formal/"protocol.json"),
        scorer_sha256=sha(candidate/"MODEL.json"),attempt=1,automatic_retry=False))
    entered=False
    try:
        out = attempt/"ADMISSION.json"
        command = [sys.executable,"-B",str(intake),"--output",str(out)]
        for key in keys:
            command += ["--"+key.replace("_","-"),str(config[key])]
        command += ["--workers",str(config.get("workers",2))]
        entered=True
        subprocess.run(command,check=True)
        receipt = read(out)
        original_gate = Path(config["gate_file"])
        need(sha(original_gate) == receipt["gate_sha256"], "cold intake differs from original gate bytes")
        files = {"ADMISSION.json":out, "GATE.json":original_gate, "THRESHOLDS.json":Path(config["thresholds"]),
            "ANONYMOUS.json":study/"scorer_blind/composite/anonymous.json",
            "DESIGN.json":study/"scorer_blind/design.json", "REGISTRATION.json":study/"registration.json",
            "MANIFEST.json":study/"scorer_blind/controls/blind/manifest.json"}
        identity=dict(scoring_protocol_sha256=receipt["protocol_sha256"],scorer_sha256=receipt["scorer_sha256"])
        generation=ipa.scoring_generation(identity)
        if generation=="r17":files["UPSTREAM_R13.json"]=study/"scorer_blind/composite/upstream-r13.json"
        result=attempt/"entry";result.mkdir(mode=0o700)
        for name,path in files.items(): shutil.copyfile(path,result/name)
        write(result/"ENTRY.json",dict(schema="kws-"+generation+"-final-ipa-entry-v1", intake_sha256=intake_pin,
            files={name:sha(path) for name,path in files.items()}, training_authority=False))
        entry(result)
        result.rename(a.output)
    except BaseException as exc:
        write(attempt/"STOP.json",dict(error_type=type(exc).__name__,error=str(exc),
            intake_attempted=entered,completed_calls=None if entered else 0,automatic_retry=False))
        raise
    write(attempt/"COMPLETED.json",dict(entry_sha256=sha(a.output/"ENTRY.json"),automatic_retry=False))
    return 0


def source_registration(a):
    raw = a.source_registration.read_bytes()
    need(hashlib.sha256(raw).hexdigest() == a.source_registration_sha256
         and raw == public(a.repo,a.source_registration_ref), "source registration protected bytes")
    registration = read(a.source_registration)
    generation=ipa.scoring_generation(registration)
    need(registration.get("schema") == "kws-"+generation+"-final-ipa-source-registration-v1"
         and registration.get("protocol_sha256") == ipa.REGISTRY_SHA256
         and registration.get("worker_sha256") == ipa.R13_WORKER_SHA256
         and registration.get("training_authority") is False, "registered source/scorer identity")
    g1 = entry(a.entry, registration["g1_entry_sha256"])
    need(registration["g1_files"] == g1["g1_files"]
         and registration["scorer_sha256"] == g1["scorer_sha256"]
         and registration["scoring_protocol_sha256"] == g1["scoring_protocol_sha256"]
         and registration["thresholds_sha256"] == g1["thresholds_sha256"], "same cold G1 and raw lock")
    if generation == "r35":
        import r35_g2
        return r35_g2.verify_public_registration(a, registration, g1)
    receipt=read(a.entry/"ADMISSION.json")
    refs=[receipt[k] for k in ("registration_ref","calibration_ref","blind_result_ref")]
    need(public(a.repo,refs[0])==(a.entry/"REGISTRATION.json").read_bytes(),"G1 public registration bytes")
    calibration=json.loads(public(a.repo,refs[1]))
    need(calibration["threshold_lock_file_sha256"]==g1["thresholds_sha256"]
         and calibration["registration_sha256"]==g1["g1_files"]["REGISTRATION.json"],"G1 public frozen cut")
    original=(a.entry/"GATE.json").read_bytes();published=public(a.repo,refs[2])
    if published!=original:
        summary=json.loads(published)
        need(summary.get("gate_file_sha256")==g1["g1_files"]["GATE.json"] and summary.get("gate")==json.loads(original)
             and summary.get("registration_commit")==refs[0].split(":",1)[0]
             and summary.get("calibration_commit")==refs[1].split(":",1)[0]
             and summary.get("threshold_lock_file_sha256")==g1["thresholds_sha256"]
             and summary.get("training_authority") is False,"G1 public original verdict")
    chain=[r.split(":",1)[0] for r in refs]+[a.source_registration_ref.split(":",1)[0]]
    need(len(set(chain))==4,"source registration follows the three distinct G1 commitments")
    for before,after in zip(chain,chain[1:]):
        subprocess.run(["git","-C",str(a.repo),"merge-base","--is-ancestor",before,after],check=True)
    return registration,g1


def previous_gates(a, registration, g1, role, current=None):
    files = {read(path)["role"]:path for path in a.prior_gate}
    need(len(files)==len(a.prior_gate) and set(files)==set(PRIOR[role]), "prior G2 role roster")
    used_ids,used_pcm=set(),set()
    comparison_sources=[]
    for previous in PRIOR[role]:
        path = files[previous]
        need(sha(path)==registration.get("completed_gates",{}).get(previous), "committed previous gate bytes")
        packet = read(path)
        need(packet.get("schema")=="kws-final-ipa-gate-v1" and packet.get("passed") is True
             and packet.get("planned_rows")==ipa.GATES[previous]
             and packet.get("receipt_count")==4*ipa.GATES[previous]
             and all(packet.get(k)==v for k,v in ipa.scoring_identity(g1).items()), "previous G2 outcome")
        planned=registration["preregistered"][previous]
        acquired=registration["native_acquisitions"][previous]
        need(packet.get("batch_id")==planned["batch_id"] and packet.get("design_sha256")==planned["design_sha256"]
             and ipa.is_digest(packet.get("evidence_sha256")), "previous G2 design binding")
        ipa.verify_native_acquisition(packet,dict(model_gguf_sha256=registration["model_gguf_sha256"],
            native_acquisition={previous:dict(plan_sha256=planned["native_plan_sha256"],seal_sha256=acquired["seal_sha256"])}))
        ipa.verify_gate_counts(packet)
        ipa.verify_r13_score_binding(packet,g1)
        if ipa.scoring_generation(g1)=="r17":
            ipa.verify_r17_anonymous((path.parent/"ANONYMOUS.json").read_bytes(),
                (path.parent/"UPSTREAM_R13.json").read_bytes(),packet["r17_binding"],g1,
                read(a.entry/"THRESHOLDS.json")["thresholds"])
        elif ipa.scoring_generation(g1)=="r35":
            import r35_g2
            evidence=read(path.parent/"FINAL_IPA_EVIDENCE.json")
            need(ipa.digest(evidence)==packet["evidence_sha256"]
                 and evidence["r35_binding"]==packet["r35_binding"],"R35 prior original evidence")
            r35_g2.verify_anonymous({name:(path.parent/name).read_bytes() for name in r35_g2.SCORING_FILES},
                                    evidence,g1)
        custody=path.parent/"native"/previous
        need(sha(custody/"PLAN.json")==planned["native_plan_sha256"]
             and sha(custody/"SEALED.json")==acquired["seal_sha256"], "prior native custody bytes")
        plan,seal=read(custody/"PLAN.json"),read(custody/"SEALED.json")
        need(plan["role"]==previous and plan["batch_id"]==planned["batch_id"]
             and seal["plan_sha256"]==planned["native_plan_sha256"]
             and set(plan["mothers"])==set(seal["mothers"]), "prior native custody binding")
        ids=set(plan["mothers"]); pcm={m["mother_pcm_sha256"] for m in seal["mothers"].values()}
        need(len(ids)==len(pcm)==ipa.NATIVE_SIZES[previous][0] and not ids&used_ids and not pcm&used_pcm,
             "reused native mother across G2 roles")
        used_ids.update(ids);used_pcm.update(pcm)
        if previous in ("voxcpm_targets","voxcpm_nears"):
            comparison_sources.append(plan.get("sources",{}))
        elif previous=="voxcpm_confirmation":
            verify_confirmation_sources(plan,comparison_sources)
    if current is not None:
        plan,seal=current
        need(not set(plan["mothers"])&used_ids
             and (seal is None or not {m["mother_pcm_sha256"] for m in seal["mothers"].values()}&used_pcm),
             "fresh independent mother required across G2/formal roles")
        if role=="voxcpm_confirmation":
            verify_confirmation_sources(plan,comparison_sources)
    return used_ids,used_pcm


def verify_confirmation_sources(plan,comparisons):
    """The final plan requires two new synthetic sources for confirmation."""
    sources=plan.get("sources",{})
    need(len(sources)==2 and len(comparisons)==2 and all(len(s)==2 for s in comparisons),
         "two new confirmation sources with both preceding comparisons")
    for key in ("source_speaker_id","pcm_sha256"):
        current={s.get(key) for s in sources.values()}
        prior={s.get(key) for group in comparisons for s in group.values()}
        need(len(current)==2 and None not in current|prior and not current&prior,
             "confirmation sources must be distinct from comparison references:"+key)


def project(design, blob, captures, cuts, readback, identity):
    """Join immutable anonymous observations to intent only after R13 scoring."""
    measured = {r["id"]:r for r in blob["rows"]}
    need(len(measured)==len(blob["rows"])==len(design["rows"])
         and set(measured)=={r["id"] for r in design["rows"]}==set(captures), "R13 measured universe")
    rows=[]
    for source in design["rows"]:
        row=measured[source["id"]]
        actual=readback(row,cuts)
        need(actual==row["research_decision"] and actual in ipa.NAMED|{"OTHER","UNKNOWN"},
             "R13 conditional cut readback")
        rows.append(dict(id=source["id"],pcm_sha256=row["pcm_sha256"],condition_id=source["condition_id"],
            acoustic_id=actual,open_condition_id=row["open_id"] if actual=="OTHER" else None,
            receipt_sha256=captures[source["id"]]))
    return dict(schema="kws-final-ipa-evidence-v1",role=design["role"],batch_id=design["batch_id"],
                **identity,rows=rows,rows_sha256=ipa.digest(rows))


def generate(a):
    """Execute every planned native mother once, retaining failed/limited returns."""
    registration,g1=source_registration(a)
    design=read(a.design);source_contract().validate(design);role=design["role"]
    need(role in PRIOR and registration.get("generator_sha256")==sha(__file__),"registered generation implementation")
    enrolled=registration["preregistered"][role]
    need(sha(a.design)==enrolled["design_sha256"] and design["batch_id"]==enrolled["batch_id"],"registered generation design")
    plan_path=a.native_journal/"PLAN.json";plan=read(plan_path);runtime=plan["runtime"]
    need(sha(plan_path)==enrolled["native_plan_sha256"] and plan["role"]==role
         and plan["batch_id"]==design["batch_id"] and plan["design_sha256"]==sha(a.design)
         and len(plan["mothers"])==ipa.NATIVE_SIZES[role][0] and len(plan["rows"])==ipa.NATIVE_SIZES[role][1],
         "native generation plan")
    previous_gates(a,registration,g1,role,(plan,None))
    binary=a.kit/"journaled/bin/voxcpm_tts";model=a.kit/"model/VoxCPM1.5-Q8_0-AudioVAE-F16.gguf"
    need(sha(binary)==runtime["binary_sha256"]==NATIVE_BINARY_SHA
         and sha(model)==runtime["gguf_sha256"]==registration["model_gguf_sha256"]==NATIVE_GGUF_SHA,
         "restored native program and GGUF")
    need(runtime["backend"]=="cpu" and runtime["threads"]==2 and runtime["cfg_value"]==2.0
         and runtime["inference_timesteps"]==10,"fixed native runtime operands")
    libs=a.kit/"journaled/lib"
    need({p.name for p in libs.iterdir()}==set(runtime["libraries"])
         and all(sha(libs/k)==v for k,v in runtime["libraries"].items()),"native linked library bytes")
    probe=a.kit/"source/input-probe"
    need(sha(probe/"voxcpm_native_journal.py")==JOURNAL_SHA and sha(probe/"verify.py")==PROBE_SHA,"native journal executable")
    journal=module(probe/"voxcpm_native_journal.py","r13_generate_journal");journal.PROBE=probe
    encoder=journal.original_encoder(a.native_journal/"tokenizer")
    env=dict(PATH="/usr/bin:/bin",LD_LIBRARY_PATH=str(libs),LANG="C.UTF-8")
    by_id={r["id"]:r for r in design["rows"]}
    need(set(by_id)==set(plan["rows"]) and {r["parent_id"] for r in plan["rows"].values()}==set(plan["mothers"]),"native row/mother universe")
    # All input and reference inspection is silent and precedes the first request.
    for i,mother in plan["mothers"].items():
        need(re.fullmatch("[a-f0-9]{32}",i),"safe native mother identifier")
        source=plan["sources"][mother["voice_family"]]
        need(source.get("origin")=="synthetic" and source.get("role") in ("train","development")
             and bool(source.get("rights_ref")) and ipa.is_digest(source.get("engine_package_sha256"))
             and source.get("wav_sha256")==mother["reference_wav_sha256"]
             and source.get("pcm_sha256")==mother["prompt_pcm_sha256"],"registered synthetic-only reference lineage")
        reference=a.native_journal/"references"/(mother["reference_wav_sha256"]+".wav")
        need(sha(reference)==mother["reference_wav_sha256"]
             and journal.sha(journal.pcm16(reference.read_bytes())[1])==mother["prompt_pcm_sha256"],"synthetic reference operands")
        ids=read(a.native_journal/"inputs"/(i+".json"))
        need(sha(a.native_journal/"inputs"/(i+".json"))==mother["token_plan_sha256"]
             and ids=={k:mother[k] for k in ("target_ids","conditioning_ids")}
             and ids["target_ids"]==encoder(mother["input_text"])
             and ids["conditioning_ids"]==encoder(mother["prompt_text"]+mother["input_text"])+[101],"official token input")
        inspect=json.loads(subprocess.check_output([binary,"--inspect-input","--model-path",model,"--text",mother["input_text"],
            "--prompt-text",mother["prompt_text"],"--seed",str(mother["seed"])],env=env))
        need(all(inspect[k]==ids[k] for k in ids),"native/Python token input disagreement")
    for i,row in plan["rows"].items():
        journal.validate_source(by_id[i],plan["mothers"][row["parent_id"]],row["speed"],row.get("crop_16k"))
    # A reused or interrupted directory cannot start a second source attempt.
    mothers=a.native_journal/"mothers";mothers.mkdir(exist_ok=False)
    failed=[]
    for i,mother in plan["mothers"].items():
        folder=mothers/i;folder.mkdir()
        reference=a.native_journal/"references"/(mother["reference_wav_sha256"]+".wav")
        ids=a.native_journal/"inputs"/(i+".json")
        write(folder/"started.json",dict(attempts=1,native_plan_sha256=enrolled["native_plan_sha256"],
                                        source_registration_sha256=a.source_registration_sha256))
        command=["bwrap","--die-with-parent","--unshare-pid","--unshare-ipc","--proc","/proc","--dev","/dev",
                 "--tmpfs","/tmp","--clearenv","--ro-bind","/usr","/usr"]
        for name in ("bin","lib","lib64"):command += ["--symlink","usr/"+name,"/"+name]
        for source,target in ((binary,"/bin-tts"),(libs,"/runtime"),(model,"/model.gguf"),(reference,"/prompt.wav"),(ids,"/ids.json")):
            command += ["--ro-bind",str(source.resolve()),target]
        command += ["--bind",str(folder.resolve()),"/out","--chdir","/tmp","--setenv","LD_LIBRARY_PATH","/runtime",
            "--setenv","OMP_NUM_THREADS","2","/bin-tts","--native-journal","--text",mother["input_text"],
            "--prompt-text",mother["prompt_text"],"--prompt-audio","/prompt.wav","--model-path","/model.gguf",
            "--output","/out/mother.wav","--backend","cpu","--threads","2","--seed",str(mother["seed"]),
            "--inference-timesteps","10","--cfg-value","2","--token-plan","/ids.json"]
        start=time.monotonic()
        with (folder/"stderr").open("xb") as log:result=subprocess.run(command,stdout=log,stderr=log,check=False)
        returned=dict(attempts=1,returncode=result.returncode,elapsed_seconds=time.monotonic()-start,
                      native_wav_present=(folder/"mother.wav").exists())
        write(folder/"returned.json",returned)
        try:
            need(result.returncode==0,"native process failed")
            record=journal.verify_mother(mother,runtime,encoder,reference.read_bytes(),
                (folder/"stderr").read_bytes(),(folder/"mother.wav").read_bytes())
            write(folder/"verification.json",dict(verified=True,**record))
        except (ValueError,OSError,KeyError) as error:
            failed.append(i);write(folder/"verification.json",dict(verified=False,error=str(error)))
        print(json.dumps(dict(mother=i,returned=returned,verified=i not in failed)),flush=True)
    write(a.native_journal/"GENERATION.json",dict(planned_mothers=len(plan["mothers"]),attempted_mothers=len(plan["mothers"]),
        failed=failed,retries=0,training_authority=False,frame_cap_rule="min(6 * target_tokens + 10, 2000)",
        note="Paired seeds; text-derived frame caps differ by input mode. A frame-limited first return fails acquisition."))
    if failed:return 2
    receipt=journal.seal_returned(a.native_journal,enrolled["native_plan_sha256"],enrolled["design_sha256"],a.stage)
    shutil.copyfile(a.stage/"SEALED.json",a.native_journal/"SEALED.json")
    print(json.dumps(receipt,sort_keys=True))
    return 0


def score_batch(a,g1,protocol,verifier,blind,manifest,composite,grammar):
    """Use the admitted generation's real encoders and preserve its first scoring return."""
    generation=ipa.scoring_generation(g1)
    base=a.candidate/"base13" if generation=="r17" else a.candidate
    enrolled=read(manifest)["rows"];enroll={r["id"]:r for r in enrolled};size=len(enrolled)
    env=dict(os.environ,OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1",PYTHONDONTWRITEBYTECODE="1")
    middle,english=composite/"middle",composite/"english"
    attempt=composite/"verification-attempt"
    if generation=="r17":
        verifier.attempts.start(attempt,dict(stage="G2-scoring",rows=size,scorer_sha256=g1["scorer_sha256"],
            protocol_sha256=g1["scoring_protocol_sha256"],training_authority=False))
    def invoke(name,caps,action,completed=None):
        return verifier.attempts.invoke(attempt,name,caps,action,completed) if generation=="r17" else action()
    try:
        invoke("middle",{"middle_encoder":size},lambda:subprocess.run([a.encoder_python,"-IB",base/"components/encode_middle.py","--source",blind,
            "--weights",a.weights,"--manifest-sha",sha(manifest),"--output",middle],env=env,check=True))
        invoke("english",{"english_encoder":size},lambda:verifier.english_measure.calculate(a.encoder_python,base,a.english_weights,blind,english,env))
        invoke("native",{"native_replay":size},lambda:subprocess.run([a.encoder_python,"-IB",a.formal/"native_measure.py","--candidate",base,
            "--weights",a.weights,"--manifest",manifest,"--captures",a.stage/"observations/phoneme",
            "--expected-lock",protocol["native_initialization_sha256"]["phoneme"]],env=env,check=True))
        _,digests=verifier.observers(a.stage,enroll,protocol["native_initialization_sha256"])
        output=composite/"anonymous.json";lock=a.entry/"THRESHOLDS.json"
        command=[a.scorer_python,"-B",a.candidate/"score.py","score","--english",english,
            "--english-seal",english/"sealed.json","--english-seal-sha",sha(english/"sealed.json"),
            "--manifest",manifest,"--manifest-sha",sha(manifest),"--audio-dir",blind,
            "--emissions",a.stage/"observations/phoneme","--emission-names","id","--middle",middle,
            "--middle-seal",middle/"sealed.json","--middle-seal-sha",sha(middle/"sealed.json"),
            "--open-phones",grammar,"--open-phones-sha",sha(grammar),"--thresholds",lock,
            "--thresholds-sha",g1["thresholds_sha256"],"--output",output,"--workers",str(a.workers)]
        if generation=="r17":command += ["--upstream-output",composite/"upstream-r13.json"]
        def completed():
            rows=read(composite/"upstream-r13.json")["rows"]
            return dict(scorer_rows=len(rows),z12_encoder=sum(r["open_id"] is None and
                (r["winner"] in ("MERO","VOSEN") or r["winner"]=="BOSEN_Z" and r["frames"]>=3) for r in rows))
        invoke("scorer",{"scorer_rows":size,"z12_encoder":size},lambda:subprocess.run(command,env=env,check=True),completed)
        blob=read(output)
        need(blob["schema"]=="kws-contrast-pronunciation-"+generation+"-anonymous-v1"
             and blob["model_manifest_sha256"]==g1["scorer_sha256"]
             and blob["manifest_sha256"]==sha(manifest) and blob["thresholds_sha256"]==g1["thresholds_sha256"]
             and blob["threshold_source"]==("external-frozen-R17" if generation=="r17" else "external-frozen")
             and blob["common_open_sha256"]==sha(grammar),"frozen anonymous score identity")
        if generation=="r17":
            verifier.component.readback(blob,composite/"upstream-r13.json",english,read(lock)["thresholds"],
                                       verifier.component.load_guard(a.candidate),a.candidate)
        for row in blob["rows"]:
            original=enroll[row["id"]];native,middle_pin,frames,capture=digests[row["id"]]
            need(all(row[k]==original[k] for k in ("pcm_sha256","wav_sha256","samples"))
                 and row["logits_sha256"]==native and row["middle_sha256"]==middle_pin
                 and row["frames"]==frames and row["native_capture_sha256"]==capture,"score and original capture join")
            if generation=="r13":verifier.component.row(row)
    except BaseException as exc:
        if generation=="r17":verifier.attempts.finish(attempt,error=exc)
        raise
    if generation=="r17":verifier.attempts.finish(attempt,passed=True)
    return blob


def evaluate(a):
    registration,g1=source_registration(a)
    if ipa.scoring_generation(g1)=="r35":
        import r35_g2
        return r35_g2.evaluate(a)
    contract=source_contract()
    design=read(a.design)
    contract.validate(design)
    role=design["role"]
    need(role in PRIOR and sha(a.design)==registration["preregistered"][role]["design_sha256"]
         and design["batch_id"]==registration["preregistered"][role]["batch_id"], "registered native source design")
    previous_gates(a,registration,g1,role)
    protocol,verifier=locked_formal(a.formal,a.candidate)
    need(sha(a.formal/"protocol.json")==g1["scoring_protocol_sha256"],
         "same formal protocol as the admitted G1 round")
    journal_path=a.probe/"voxcpm_native_journal.py"
    need(sha(journal_path)==JOURNAL_SHA and sha(a.probe/"verify.py")==PROBE_SHA, "frozen native acquisition verifier")
    journal=module(journal_path,"r13_native_acquisition"); journal.PROBE=a.probe
    blind=a.stage/"controls/blind"; manifest=blind/"manifest.json"
    enrolled=read(manifest)["rows"]
    need(len(enrolled)==len(design["rows"]) and {r["id"] for r in enrolled}=={r["id"] for r in design["rows"]}
         and all(set(r)=={"id","pcm_sha256","wav_sha256","samples"} for r in enrolled), "anonymous source manifest")
    pcm={r["id"]:r["pcm_sha256"] for r in enrolled}
    need(len(set(pcm.values()))==len(enrolled), "reused observed PCM")
    for row in enrolled:
        path=blind/(row["id"]+".wav")
        need(sha(path)==row["wav_sha256"],"original observed WAV")
        with wave.open(str(path)) as stream:
            need(stream.getparams()[:4]==(1,2,16000,row["samples"])
                 and hashlib.sha256(stream.readframes(row["samples"])).hexdigest()==row["pcm_sha256"],"original observed PCM")
    binding=journal.verify_batch(a.native_journal,design,pcm,registration)
    need(binding["gguf_sha256"]==registration["model_gguf_sha256"],"registered generated GGUF")
    previous_gates(a,registration,g1,role,(read(a.native_journal/"PLAN.json"),read(a.native_journal/"SEALED.json")))
    # The four observers have already returned once. Fresh local encoders verify
    # their tensors; their ASR transcripts remain diagnostics, never row labels.
    verifier.pins(a.stage,pcm,protocol)
    composite=a.stage/"composite"; composite.mkdir(exist_ok=False)
    grammar=composite/"open-phones.json"; write(grammar,design["open_phones"])
    output=composite/"anonymous.json"; lock=a.entry/"THRESHOLDS.json"
    blob=score_batch(a,g1,protocol,verifier,blind,manifest,composite,grammar)
    captures={r["id"]:{p:sha(a.stage/"observations"/p/(r["id"]+".capture.json")) for p in ipa.PROVIDERS} for r in enrolled}
    evidence=project(design,blob,captures,read(lock)["thresholds"],verifier.cut_readback.verdict,ipa.scoring_identity(g1))
    evidence["native_acquisition"]=binding
    generation=ipa.scoring_generation(g1);binding_key=ipa.score_binding_key(g1)
    evidence[binding_key]=dict(schema="kws-"+generation+"-final-ipa-score-binding-v1",source_protocol_sha256=ipa.REGISTRY_SHA256,
        g1_admission_sha256=g1["g1_files"]["ADMISSION.json"],anonymous_sha256=sha(output),source_manifest_sha256=sha(manifest),
        source_registration_sha256=a.source_registration_sha256,design_sha256=sha(a.design),worker_sha256=ipa.R13_WORKER_SHA256)
    if generation=="r17":
        evidence[binding_key]["upstream_anonymous_sha256"]=sha(composite/"upstream-r13.json")
        ipa.verify_r17_anonymous(output.read_bytes(),(composite/"upstream-r13.json").read_bytes(),
                                 evidence[binding_key],g1,read(lock)["thresholds"])
    a.output.mkdir(mode=0o700,exist_ok=False)
    native=a.output/"native"/role; native.mkdir(parents=True)
    for name in ("PLAN.json","SEALED.json"): shutil.copyfile(a.native_journal/name,native/name)
    if role=="formal96":
        lineage=journal.formal_sources(native,binding)
        for row in evidence["rows"]: row["native_source"]=lineage[row["id"]]
        evidence["rows_sha256"]=ipa.digest(evidence["rows"])
    write(a.output/"FINAL_IPA_EVIDENCE.json",evidence)
    for name,path in {"ANONYMOUS.json":output,"DESIGN.json":a.design,"MANIFEST.json":manifest,
                      "SOURCE_REGISTRATION.json":a.source_registration}.items(): shutil.copyfile(path,a.output/name)
    if generation=="r17":shutil.copyfile(composite/"upstream-r13.json",a.output/"UPSTREAM_R13.json")
    if role=="formal96": return 0
    gate=contract.gates(design,evidence,sha(a.design))
    gate.update(native_acquisition=binding,**{binding_key:evidence[binding_key]})
    write(a.output/"GATE.json",gate)
    return 0 if gate["passed"] else 2


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    modes=parser.add_subparsers(dest="mode",required=True)
    p=modes.add_parser("admit-g1")
    p.add_argument("--config",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    for mode in ("generate","evaluate"):
        p=modes.add_parser(mode)
        common=("entry","source-registration","repo","stage","design","native-journal")
        extra=("kit",) if mode=="generate" else ("formal","candidate","probe","weights","english-weights","encoder-python","scorer-python","output")
        for name in (*common,*extra):p.add_argument("--"+name,type=Path,required=True)
        for name in ("source-registration-sha256","source-registration-ref"):p.add_argument("--"+name,required=True)
        p.add_argument("--prior-gate",type=Path,action="append",default=[])
        p.add_argument("--workers",type=int,default=2)
    a=parser.parse_args(argv)
    return {"admit-g1":admit,"generate":generate,"evaluate":evaluate}[a.mode](a)


if __name__=="__main__":
    raise SystemExit(main())
