"""Byte/schema bridge tests only: no synthesis, model forward or genuine G1 pass."""
import copy
import json
from pathlib import Path
import sys
import tempfile
import shutil
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"research/english_kws_v7"))
sys.path.insert(0,str(ROOT/"tests"))
import english_kws_v7_final_ipa as ipa
import english_kws_v7_r13_bridge as bridge
import english_kws_v7_voxcpm_packet as packet_builder
import test_english_kws_dual_track_v7_silver as legacy


class R13BridgeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        legacy.V7AdmissionTests.setUpClass()

    @classmethod
    def tearDownClass(cls):
        legacy.V7AdmissionTests.tearDownClass()

    def fixture(self, protocol=ipa.R13_SCORING_PROTOCOL_SHA256):
        case=legacy.V7AdmissionTests("test_exact_candidate_relative_manifests_and_split")
        case.setUp(); case.r13_fixture(protocol)
        return case

    def test_narrow_g1_entry_does_not_require_or_invent_future_gates(self):
        case=self.fixture();folder=case.root/"g1/r13"
        path=folder/"ENTRY.json"
        path.write_text(json.dumps(dict(schema="kws-r13-final-ipa-entry-v1",intake_sha256=bridge.INTAKE_SHA,
            files=case.plan["final_ipa"]["g1_files"],training_authority=False)))
        result=bridge.entry(folder,bridge.sha(path))
        self.assertNotIn("gates",result)
        self.assertNotIn("formal_evidence_sha256",result)
        self.assertEqual(result["thresholds_sha256"],bridge.sha(folder/"THRESHOLDS.json"))
        with self.assertRaisesRegex(ValueError,"entry raw pin"):
            bridge.entry(folder,"f"*64)

    def test_exact_protocol_intake_pairs_and_cross_round_rejection(self):
        self.assertEqual(set(bridge.INTAKE_BY_PROTOCOL),set(ipa.SCORING_ROUNDS))
        for protocol,intake in bridge.INTAKE_BY_PROTOCOL.items():
            with self.subTest(protocol=protocol):
                case=self.fixture(protocol);g1=case.plan["final_ipa"]
                folder=case.root/ipa.g1_directory(g1);generation=ipa.scoring_generation(g1)
                value=dict(schema="kws-"+generation+"-final-ipa-entry-v1",intake_sha256=intake,
                    files=case.plan["final_ipa"]["g1_files"],training_authority=False)
                path=folder/"ENTRY.json";path.write_text(json.dumps(value))
                self.assertEqual(bridge.entry(folder)["scoring_protocol_sha256"],protocol)
                value["intake_sha256"]=next((pin for pin in bridge.INTAKE_BY_PROTOCOL.values() if pin!=intake),"f"*64)
                path.write_text(json.dumps(value))
                with self.assertRaisesRegex(ValueError,"intake entry"):
                    bridge.entry(folder)
        case=self.fixture("e"*64);folder=case.root/"g1/r13"
        (folder/"ENTRY.json").write_text(json.dumps(dict(schema="kws-r13-final-ipa-entry-v1",
            intake_sha256=bridge.INTAKE_SHA,files=case.plan["final_ipa"]["g1_files"],training_authority=False)))
        with self.assertRaisesRegex(ValueError,"intake entry"):
            bridge.entry(folder)

    def test_intake_failure_keeps_nested_first_return_and_blocks_retry_or_dangling_paths(self):
        """Mock only the cold subprocess; exercise real custody and ENTRY consumers."""
        case=self.fixture(ipa.R17_SCORING_PROTOCOL_SHA256)
        g1=case.plan["final_ipa"];fixture=case.root/ipa.g1_directory(g1)
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);formal=root/"formal";candidate=root/"candidate";intake=root/"intake.py"
            study=root/"study";config=root/"config.json"
            paths={"ANONYMOUS.json":"scorer_blind/composite/anonymous.json",
                   "UPSTREAM_R13.json":"scorer_blind/composite/upstream-r13.json",
                   "DESIGN.json":"scorer_blind/design.json", "REGISTRATION.json":"registration.json",
                   "MANIFEST.json":"scorer_blind/controls/blind/manifest.json"}
            for name,relative in paths.items():
                target=study/relative;target.parent.mkdir(parents=True,exist_ok=True)
                shutil.copyfile(fixture/name,target)
            value={k:"fixture-unused" for k in ("history","repo","weights","english_weights",
                "encoder_python","scorer_python","registration_ref","calibration_ref","blind_result_ref")}
            value.update(formal=str(formal),candidate=str(candidate),intake=str(intake),study=str(study),
                thresholds=str(fixture/"THRESHOLDS.json"),gate_file=str(fixture/"GATE.json"))
            bridge.write(config,value)
            real_sha=bridge.sha
            pins={formal/"protocol.json":ipa.R17_SCORING_PROTOCOL_SHA256,
                  candidate/"MODEL.json":ipa.R17_SCORER_SHA256,
                  intake:bridge.INTAKE_BY_PROTOCOL[ipa.R17_SCORING_PROTOCOL_SHA256]}
            def fixture_pin(path):return pins[Path(path)] if Path(path) in pins else real_sha(path)
            def returned(command,check):
                out=Path(command[command.index("--output")+1])
                nested=out.with_name(out.name+".verification-attempt");nested.mkdir()
                bridge.write(nested/"STARTED.json",{"fixture_only":True})
                (nested/"upstream-r13.json").write_bytes((fixture/"UPSTREAM_R13.json").read_bytes())
                if out.parent.name.startswith("failed"):
                    bridge.write(nested/"STOP.json",{"fixture_only":True,"completed_calls":None})
                    raise subprocess.CalledProcessError(2,command)
                out.write_bytes((fixture/"ADMISSION.json").read_bytes())
            with patch.object(bridge,"locked_formal",return_value=({},None)),\
                 patch.object(bridge,"sha",side_effect=fixture_pin),\
                 patch.object(bridge.subprocess,"run",side_effect=returned) as call:
                failed=SimpleNamespace(config=config,output=root/"failed")
                with self.assertRaises(subprocess.CalledProcessError):bridge.admit(failed)
                attempt=root/"failed.started"
                self.assertTrue(bridge.read(attempt/"STOP.json")["intake_attempted"])
                self.assertIsNone(bridge.read(attempt/"STOP.json")["completed_calls"])
                self.assertEqual((attempt/"ADMISSION.json.verification-attempt/upstream-r13.json").read_bytes(),
                                 (fixture/"UPSTREAM_R13.json").read_bytes())
                with self.assertRaisesRegex(ValueError,"preexisting G1 entry or attempt"):bridge.admit(failed)
                self.assertEqual(call.call_count,1)
                good=SimpleNamespace(config=config,output=root/"good")
                self.assertEqual(bridge.admit(good),0)
                self.assertEqual(bridge.entry(good.output)["scorer_sha256"],ipa.R17_SCORER_SHA256)
                self.assertEqual((good.output/"UPSTREAM_R13.json").read_bytes(),(fixture/"UPSTREAM_R13.json").read_bytes())
                self.assertTrue((root/"good.started/COMPLETED.json").is_file())
                for suffix in ("", ".started"):
                    with self.subTest(dangling=suffix):
                        output=root/("dangling-output" if not suffix else "dangling-attempt")
                        Path(str(output)+suffix).symlink_to(root/"never-created")
                        with self.assertRaisesRegex(ValueError,"preexisting G1 entry or attempt"):
                            bridge.admit(SimpleNamespace(config=config,output=output))
                self.assertEqual(call.call_count,2)

    def test_r17_source_registration_rejects_unpublished_bytes_and_missing_real_entry(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);path=root/"registration.json"
            registration=dict(schema="kws-r17-final-ipa-source-registration-v1",protocol_sha256=ipa.REGISTRY_SHA256,
                scorer_sha256=ipa.R17_SCORER_SHA256,scoring_protocol_sha256=ipa.R17_SCORING_PROTOCOL_SHA256,
                worker_sha256=ipa.R13_WORKER_SHA256,training_authority=False,g1_entry_sha256="1"*64)
            bridge.write(path,registration)
            a=SimpleNamespace(source_registration=path,source_registration_sha256=bridge.sha(path),
                source_registration_ref="4"*40+":research/fixture.json",repo=root,entry=root/"missing-g1")
            with patch.object(bridge,"public",return_value=b"{}"),patch.object(bridge,"entry") as cold:
                with self.assertRaisesRegex(ValueError,"protected bytes"):bridge.source_registration(a)
                cold.assert_not_called()
            with patch.object(bridge,"public",return_value=path.read_bytes()),patch.object(bridge.subprocess,"run") as run:
                with self.assertRaises(FileNotFoundError):bridge.source_registration(a)
                run.assert_not_called()

    def test_r17_scoring_uses_nested_base_and_keeps_failed_upstream_return(self):
        """No encoders: record actual invocation paths and fail after upstream bytes exist."""
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);composite=root/"composite";composite.mkdir()
            blind=root/"blind";blind.mkdir();manifest=blind/"manifest.json"
            bridge.write(manifest,{"rows":[{"id":"one","pcm_sha256":"1"*64}]})
            grammar=composite/"open-phones.json";bridge.write(grammar,{})
            commands=[];english_bases=[]
            def start(path,metadata):path.mkdir();bridge.write(path/"STARTED.json",metadata)
            def invoke(path,name,caps,action,completed):return action()
            def finish(path,passed=None,error=None):bridge.write(path/("STOP.json" if error else "COMPLETED.json"),
                {"fixture_only":True,"error":str(error)})
            def calculate(python,base,weights,source,output,env):
                english_bases.append(base);output.mkdir();bridge.write(output/"sealed.json",{})
            verifier=SimpleNamespace(attempts=SimpleNamespace(start=start,invoke=invoke,finish=finish),
                english_measure=SimpleNamespace(calculate=calculate),observers=lambda *args:({},{}))
            a=SimpleNamespace(candidate=root/"candidate",formal=root/"formal",stage=root/"stage",entry=root/"entry",
                weights=root/"weights",english_weights=root/"english-weights",encoder_python="fixture-encoder",
                scorer_python="fixture-scorer",workers=1)
            g1=dict(scorer_sha256=ipa.R17_SCORER_SHA256,scoring_protocol_sha256=ipa.R17_SCORING_PROTOCOL_SHA256,
                thresholds_sha256="2"*64)
            def run(command,**kwargs):
                commands.append(command)
                if "--upstream-output" in command:
                    Path(command[command.index("--upstream-output")+1]).write_bytes(b"retained upstream fixture bytes\n")
                    raise subprocess.CalledProcessError(2,command)
                if "--output" in command:
                    out=Path(command[command.index("--output")+1]);out.mkdir();bridge.write(out/"sealed.json",{})
            with patch.object(bridge.subprocess,"run",side_effect=run):
                with self.assertRaises(subprocess.CalledProcessError):
                    bridge.score_batch(a,g1,{"native_initialization_sha256":{"phoneme":"3"*64}},
                        verifier,blind,manifest,composite,grammar)
            base=a.candidate/"base13"
            self.assertEqual(commands[0][2],base/"components/encode_middle.py")
            self.assertEqual(english_bases,[base])
            self.assertEqual(commands[1][commands[1].index("--candidate")+1],base)
            self.assertEqual(commands[2][2],a.candidate/"score.py")
            self.assertEqual((composite/"upstream-r13.json").read_bytes(),b"retained upstream fixture bytes\n")
            self.assertTrue((composite/"verification-attempt/STOP.json").is_file())

    def test_original_source_contract_counts_observation_not_requested_text(self):
        contract=bridge.source_contract()
        self.assertEqual(contract.protocol["roles"]["voxcpm_nears"],22)
        rows=[]
        for voice in ("synthetic-bella","synthetic-aoede"):
            for name in sorted(ipa.TARGETS):
                for arm in ("explicit","spelling"):
                    rows.append(dict(id=ipa.digest([voice,name,arm])[:32],engine="voxcpm",voice_family=voice,
                                     condition_id=name,arm=arm,seed=1))
        design=dict(schema="kws-final-ipa-design-v1",role="voxcpm_targets",batch_id="schema-fixture-only",
            protocol_sha256=ipa.REGISTRY_SHA256,rows=rows,
            open_phones={"HEY":["heɪ"],"OPEN_HEY":["heɪwɛst"],"OPEN_PLAIN":["ðəkʌp"],"PARTIAL":["heɪmɛ"]})
        contract.validate(design)
        scores=[];captures={}
        for row in rows:
            scores.append(dict(id=row["id"],pcm_sha256=ipa.digest(row["id"]),research_decision="UNKNOWN",open_id=None))
            captures[row["id"]]={p:ipa.digest([p,row["id"]]) for p in ipa.PROVIDERS}
        evidence=bridge.project(design,{"rows":scores},captures,{},lambda row,cut:"UNKNOWN",
            dict(protocol_sha256=ipa.R13_SCORING_PROTOCOL_SHA256,scorer_sha256=ipa.R13_SCORER_SHA256,thresholds_sha256="8"*64))
        gate=contract.gates(design,evidence,ipa.digest(design))
        self.assertFalse(gate["passed"])
        self.assertEqual(gate["counts"]["explicit_supported"],0)
        with self.assertRaisesRegex(ValueError,"conditional cut readback"):
            bridge.project(design,{"rows":scores},captures,{},lambda row,cut:"MERO",{})

    def prior_fixture(self,folder):
        case=self.fixture();role="voxcpm_targets";gate=copy.deepcopy(case.gates[role])
        custody=folder/"native"/role;custody.mkdir(parents=True)
        ids=[ipa.digest(["schema-mother",i])[:32] for i in range(8)]
        plan=dict(role=role,batch_id=gate["batch_id"],mothers={i:{} for i in ids})
        bridge.write(custody/"PLAN.json",plan);plan_sha=bridge.sha(custody/"PLAN.json")
        seal=dict(plan_sha256=plan_sha,mothers={i:{"mother_pcm_sha256":ipa.digest(["schema-pcm",i])} for i in ids})
        bridge.write(custody/"SEALED.json",seal);seal_sha=bridge.sha(custody/"SEALED.json")
        gate["native_acquisition"].update(plan_sha256=plan_sha,seal_sha256=seal_sha)
        path=folder/"GATE.json";bridge.write(path,gate)
        registration=dict(completed_gates={role:bridge.sha(path)},model_gguf_sha256=case.plan["final_ipa"]["model_gguf_sha256"],
            preregistered={role:dict(batch_id=gate["batch_id"],design_sha256=gate["design_sha256"],native_plan_sha256=plan_sha)},
            native_acquisitions={role:dict(seal_sha256=seal_sha)})
        return SimpleNamespace(prior_gate=[path]),registration,case.plan["final_ipa"],gate,plan,seal

    def test_prior_counts_are_checked_even_when_bad_gate_raw_hash_is_recommitted(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,reg,g1,gate,_,_=self.prior_fixture(Path(tmp))
            bridge.previous_gates(a,reg,g1,"voxcpm_nears")
            gate["counts"]["explicit_supported"]=3
            a.prior_gate[0].write_text(json.dumps(gate))
            reg["completed_gates"]["voxcpm_targets"]=bridge.sha(a.prior_gate[0])
            with self.assertRaisesRegex(ValueError,"INPUT_CONTROL_COUNTS"):
                bridge.previous_gates(a,reg,g1,"voxcpm_nears")

    def test_changed_parent_id_cannot_hide_reused_native_mother_pcm(self):
        with tempfile.TemporaryDirectory() as tmp:
            a,reg,g1,_,plan,seal=self.prior_fixture(Path(tmp))
            current=(dict(mothers={"different-id":{}}),dict(mothers={"different-id":next(iter(seal["mothers"].values()))}))
            with self.assertRaisesRegex(ValueError,"fresh independent mother"):
                bridge.previous_gates(a,reg,g1,"voxcpm_nears",current)
            current[1]["mothers"]["different-id"]={"mother_pcm_sha256":"9"*64}
            bridge.previous_gates(a,reg,g1,"voxcpm_nears",current)
            current[0]["mothers"]={next(iter(plan["mothers"])):{}}
            with self.assertRaisesRegex(ValueError,"fresh independent mother"):
                bridge.previous_gates(a,reg,g1,"voxcpm_nears",current)

    def test_formal_packet_assembly_reaches_real_inventory_and_snapshot_consumers(self):
        """Fixture external custody only; exercise assembly and all byte consumers."""
        for protocol in (ipa.R13_SCORING_PROTOCOL_SHA256,ipa.R17_SCORING_PROTOCOL_SHA256):
            with self.subTest(protocol=protocol):self.formal_packet_fixture(protocol)

    def formal_packet_fixture(self,protocol):
        case=self.fixture(protocol);generation=ipa.scoring_generation(case.plan["final_ipa"])
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);native=root/"native";native.mkdir()
            plan=json.loads((case.root/"native/formal96/PLAN.json").read_bytes())
            seal=json.loads((case.root/"native/formal96/SEALED.json").read_bytes())
            group_by_family={g["voice_family"]:g for g in case.corpus["source_groups"]}
            for family,source in plan["sources"].items():
                g=group_by_family[family]
                source.update(source_speaker_id=g["source_speaker_id"],source_speaker_index=g["source_speaker_index"],
                              rights_ref=g["lineage"]["rights_ref"])
            plan["runtime"]["gguf_sha256"]=bridge.NATIVE_GGUF_SHA
            bridge.write(native/"PLAN.json",plan);seal["plan_sha256"]=bridge.sha(native/"PLAN.json")
            bridge.write(native/"SEALED.json",seal);bridge.write(native/"GENERATION.json",{"fixture_only":True})
            binding=dict(case.evidence["native_acquisition"],gguf_sha256=bridge.NATIVE_GGUF_SHA,
                         plan_sha256=bridge.sha(native/"PLAN.json"),seal_sha256=bridge.sha(native/"SEALED.json"))
            case.evidence["native_acquisition"]=binding
            for gate in case.gates.values():
                if "native_acquisition" in gate:gate["native_acquisition"]["gguf_sha256"]=bridge.NATIVE_GGUF_SHA
            stage=root/"stage";blind=stage/"controls/blind";blind.mkdir(parents=True)
            shutil.copytree(case.root/"observations",stage/"observations")
            intents=[];copied=set()
            for row,observed in zip(case.corpus["rows"],case.evidence["rows"],strict=True):
                i=observed["id"];parent=plan["rows"][i]["parent_id"];mother=plan["mothers"][parent]
                shutil.copyfile(case.root/row["wav_path"],blind/(i+".wav"))
                intents.append(dict(id=i,parent_id=parent,cell_id=row["cell_id"],condition_id=ipa.condition(row["cell_id"]),
                    engine="voxcpm",voice_family=row["voice_family"]))
                if parent in copied:continue
                copied.add(parent);folder=native/"mothers"/parent;folder.mkdir(parents=True)
                shutil.copyfile(case.root/"bases"/(row["base_id"]+".wav"),folder/"mother.wav")
                bridge.write(folder/"returned.json",dict(attempts=1,returncode=0))
                decode=dict(seed=700,target_tokens=3,max_frames=28,generated_frames=17,stop_step=16,
                            reached_frame_limit=False,stop_ignored=False)
                token=dict(schema="voxcpm-research-checked-input-v1",target_ids=[14,32,4],
                           conditioning_ids=[11,14,32,4,101],token_plan_sha256="6"*64)
                acquisition=dict(decode=decode,target_ids=token["target_ids"],conditioning_ids=token["conditioning_ids"],
                                 mother_wav_sha256=bridge.sha(folder/"mother.wav"))
                (folder/"stderr").write_text("V7_DECODE "+json.dumps(decode)+"\nV7_TOKEN_INPUT "+json.dumps(token)+
                                             "\nV7_NATIVE "+json.dumps(acquisition)+"\n")
            design=dict(schema="kws-final-ipa-design-v1",role="formal96",batch_id=case.evidence["batch_id"],
                protocol_sha256=ipa.REGISTRY_SHA256,open_phones=bridge.source_contract().protocol["formal_open"],rows=intents)
            evaluations=root/"evaluations";formal=evaluations/"formal96";formal.mkdir(parents=True)
            bridge.write(formal/"DESIGN.json",design);bridge.write(formal/"FINAL_IPA_EVIDENCE.json",case.evidence)
            if generation=="r17":
                for name in ipa.R17_SCORING_FILES:shutil.copyfile(case.root/"scoring/r17"/name,formal/name)
            (formal/"native/formal96").mkdir(parents=True)
            for name in ("PLAN.json","SEALED.json"):shutil.copyfile(native/name,formal/"native/formal96"/name)
            for role in bridge.PRIOR["formal96"]:
                path=evaluations/role;path.mkdir();bridge.write(path/"GATE.json",case.gates[role])
            roles={role:case.gates[role]["native_acquisition"] if role!="formal96" else binding for role in ipa.NATIVE_SIZES}
            source=dict(preregistered={role:dict(native_plan_sha256=p["plan_sha256"],design_sha256=bridge.sha(formal/"DESIGN.json") if role=="formal96" else case.gates[role]["design_sha256"]) for role,p in roles.items()},
                        native_acquisitions={role:dict(seal_sha256=p["seal_sha256"]) for role,p in roles.items()})
            g1={k:case.plan["final_ipa"][k] for k in ("protocol_sha256","scoring_protocol_sha256","scorer_sha256","thresholds_sha256","g1_files")}
            probe=root/"kit/source/input-probe";probe.mkdir(parents=True)
            for name in ("voxcpm_native_journal.py","verify.py"):(probe/name).write_text("fixture boundary\n")
            run=root/"run.json";bridge.write(run,dict(repository="jiying2007/kws-data",run_id="100",commit="3"*40,parent="2"*40,attempt=1))
            a=SimpleNamespace(entry=case.root/ipa.g1_directory(g1),evaluations=evaluations,native=native,kit=root/"kit",stage=stage,
                source_run=run,output=root/"packet",admission=root/"admission",snapshots=root/"snapshots",
                source_registration_sha256="a"*64)
            fake_journal=SimpleNamespace(verify_batch=lambda *args:binding,
                native_record=lambda log:json.loads(next(s for s in log.decode().splitlines() if s.startswith("V7_NATIVE "))[len("V7_NATIVE "):]))
            from contextlib import redirect_stdout
            import io
            with patch.object(bridge,"source_registration",return_value=(source,g1)),\
                 patch.object(bridge,"previous_gates",return_value=(set(),set())),\
                 patch.object(bridge,"JOURNAL_SHA",bridge.sha(probe/"voxcpm_native_journal.py")),\
                 patch.object(bridge,"PROBE_SHA",bridge.sha(probe/"verify.py")),\
                 patch.object(bridge,"module",return_value=fake_journal),redirect_stdout(io.StringIO()):
                self.assertEqual(packet_builder.build(a),0)
            corpus=bridge.read(a.output/"CORPUS_MANIFEST.json")
            self.assertEqual(len(corpus["rows"]),96)
            self.assertEqual(len(list((a.output/"bases").glob("*.wav"))),80)
            self.assertTrue(all((a.output/ipa.g1_directory(g1)/name).is_file() for name in ipa.g1_files(g1)))
            if generation=="r17":
                for name in ipa.R17_SCORING_FILES:
                    self.assertEqual((a.output/"scoring/r17"/name).read_bytes(),(formal/name).read_bytes())
            self.assertTrue(all((a.snapshots/candidate/"SNAPSHOT.json").is_file() for candidate in ipa.TARGETS))
            self.assertFalse(packet_builder.trainer.load_plan()["enabled"])

    def test_confirmation_uses_two_new_sources_even_if_aliases_are_changed(self):
        import english_kws_v7_voxcpm_prepare as prepare
        self.assertEqual(prepare.RESEARCH,("af_bella","af_aoede"))
        self.assertEqual(prepare.CONFIRMATION,("af_sarah","am_echo"))
        self.assertEqual(set(prepare.RESEARCH)&set(prepare.CONFIRMATION),set())
        def sources(names):
            return {name:dict(source_speaker_id=name,pcm_sha256=ipa.digest(name)) for name in names}
        comparisons=[sources(prepare.RESEARCH),sources(prepare.RESEARCH)]
        current=dict(sources=sources(prepare.CONFIRMATION))
        bridge.verify_confirmation_sources(current,comparisons)
        for key in ("source_speaker_id","pcm_sha256"):
            wrong=copy.deepcopy(current)
            wrong["sources"][prepare.CONFIRMATION[0]][key]=comparisons[0][prepare.RESEARCH[0]][key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError,"confirmation sources must be distinct"):
                bridge.verify_confirmation_sources(wrong,comparisons)


if __name__=="__main__":unittest.main()
