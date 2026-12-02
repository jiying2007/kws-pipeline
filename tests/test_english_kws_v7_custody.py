"""Byte/API contract fixtures only. No actual Actions identity or model execution."""
import copy
import json
from pathlib import Path
import stat
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import zipfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"automation"))
import english_kws_v7_custody as custody
import english_kws_v7_training_handoff as handoff
sys.path.insert(0,str(ROOT/"tests"))
import test_english_kws_dual_track_v7_train as training_fixtures


def write(path, value):
    raw=custody.trainer.canonical(value)+b"\n"
    path.write_bytes(raw)
    return custody.sha(raw)


class CustodyContracts(unittest.TestCase):
    def current_fixture(self):
        plan=custody.read(custody.PLAN)
        plan.update(enabled=True,status="READY_FOR_CUSTODY",next_main_before="a"*40,pipeline_commit="b"*40,
                    code_pins={name:custody.sha(name.encode()) for name in custody.CODE_FILES},
                    source_registration_sha256="c"*64,source_registration_ref="d"*40+":research/source.json")
        plan["ingress"]={"status":"BOUND","kind":"reviewed-runner-file-v1", "archive":{"sha256":"e"*64,"bytes":1},
                         "inventory_sha256":"f"*64}
        env=dict(GITHUB_ACTIONS="true",GITHUB_REPOSITORY=custody.REPO,GITHUB_EVENT_NAME="push",
                 GITHUB_REF="refs/heads/main",GITHUB_RUN_ATTEMPT="1",GITHUB_JOB="custody",
                 GITHUB_WORKFLOW_REF=custody.REPO+"/"+custody.WORKFLOW+"@refs/heads/main",
                 GITHUB_SHA="2"*40,GITHUB_RUN_ID="101")
        repo={"full_name":custody.REPO,"private":False}
        event=dict(before=plan["next_main_before"],after=env["GITHUB_SHA"],ref=env["GITHUB_REF"],forced=False,
                   deleted=False,repository=repo)
        run=dict(id=101,head_sha=env["GITHUB_SHA"],run_attempt=1,event="push",head_branch="main",
                 path=custody.WORKFLOW,status="in_progress",conclusion=None,repository=repo)
        job=dict(id=202,run_id=101,head_sha=env["GITHUB_SHA"],run_attempt=1,name="custody",status="in_progress",conclusion=None)
        commit=dict(sha=env["GITHUB_SHA"],parents=[{"sha":plan["next_main_before"]}])
        api={"/actions/runs/101":run,"/actions/runs/101/attempts/1/jobs":{"total_count":1,"jobs":[job]},
             "/commits/"+env["GITHUB_SHA"]:commit}
        return plan,env,event,api

    def test_disabled_plan_rejects_before_api_or_payload(self):
        plan=custody.read(custody.PLAN)
        self.assertFalse(custody.validate_plan(plan)["enabled"])
        with patch.object(custody,"api_get",side_effect=AssertionError("must not call")),\
             self.assertRaisesRegex(ValueError,"DISABLED_INPUT_TRANSPORT_UNBOUND"):
            custody.actual_job(plan,env={},event={})
        binding=custody.read(handoff.BINDING)
        self.assertFalse(handoff.validate_binding(binding,b"",custody.trainer.load_plan())["enabled"])

    def test_current_custody_requires_actual_run_job_parent_and_first_attempt(self):
        plan,env,event,api=self.current_fixture()
        source,details=custody.actual_job(plan,env=env,event=event,api=api.__getitem__)
        self.assertEqual(source["run_id"],101)
        self.assertEqual(details["job_id"],202)
        self.assertEqual(set(source),{"repository","run_id","commit","parent","attempt"})
        attacks=("rerun","workflow","run-head","job-head","job-id","parent","event-before")
        for attack in attacks:
            p,e,v,a=copy.deepcopy((plan,env,event,api))
            if attack=="rerun":e["GITHUB_RUN_ATTEMPT"]="2"
            elif attack=="workflow":a["/actions/runs/101"]["path"]="unrelated.yml"
            elif attack=="run-head":a["/actions/runs/101"]["head_sha"]="9"*40
            elif attack=="job-head":a["/actions/runs/101/attempts/1/jobs"]["jobs"][0]["head_sha"]="9"*40
            elif attack=="job-id":a["/actions/runs/101/attempts/1/jobs"]["jobs"][0]["id"]=0
            elif attack=="parent":a["/commits/"+env["GITHUB_SHA"]]["parents"][0]["sha"]="9"*40
            else:v["before"]="9"*40
            with self.subTest(attack=attack),self.assertRaises(ValueError):
                custody.actual_job(p,env=e,event=v,api=a.__getitem__)

    def archive_fixture(self, root, files=None):
        files={"SOURCE_REGISTRATION.json":b'{"fixture_only":true}\n'} if files is None else files
        archive=root/"input.zip"
        with zipfile.ZipFile(archive,"w") as target:
            for name,raw in files.items():target.writestr(name,raw)
        inventory=root/"INPUT_FILES.json"
        write(inventory,dict(schema="kws-v7-custody-input-files-v1",
            files=[dict(path=name,bytes=len(raw),sha256=custody.sha(raw)) for name,raw in files.items()]))
        return archive,inventory,custody.file_pin(archive),custody.file_pin(inventory)["sha256"]

    def test_frozen_input_inventory_preserves_exact_bytes(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);archive,inventory,pin,inventory_sha=self.archive_fixture(root)
            custody.extract_inventory(archive,inventory,root/"out",pin,inventory_sha)
            self.assertEqual((root/"out/SOURCE_REGISTRATION.json").read_bytes(),b'{"fixture_only":true}\n')

    def test_rehashed_archive_cannot_add_paths_aliases_or_symlinks(self):
        for attack in ("extra","traversal","symlink","bad-member-sha","future-source-run"):
            with self.subTest(attack=attack),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);archive,inventory,pin,inventory_sha=self.archive_fixture(root)
                if attack=="extra":
                    with zipfile.ZipFile(archive,"a") as target:target.writestr("unlisted.pcm",b"fixture")
                elif attack in ("traversal","future-source-run"):
                    name="../escape" if attack=="traversal" else "SOURCE_RUN.json"
                    archive.unlink();archive,inventory,pin,inventory_sha=self.archive_fixture(root,{name:b"fixture"})
                elif attack=="symlink":
                    with zipfile.ZipFile(archive,"w") as target:
                        info=zipfile.ZipInfo("SOURCE_REGISTRATION.json");info.external_attr=(stat.S_IFLNK|0o777)<<16
                        target.writestr(info,b'{"fixture_only":true}\n')
                else:
                    body=custody.read(inventory);body["files"][0]["sha256"]="a"*64;write(inventory,body)
                    inventory_sha=custody.file_pin(inventory)["sha256"]
                pin=custody.file_pin(archive)
                with self.assertRaises(ValueError):custody.extract_inventory(archive,inventory,root/"out",pin,inventory_sha)
                self.assertFalse((root/"escape").exists())

    def completed_fixture(self):
        plan,env,event,api=self.current_fixture()
        run=api["/actions/runs/101"];run.update(status="completed",conclusion="success")
        job=api["/actions/runs/101/attempts/1/jobs"]["jobs"][0];job.update(status="completed",conclusion="success")
        api["/actions/jobs/202"]=job
        source=dict(repository=custody.REPO,run_id=101,commit=env["GITHUB_SHA"],parent=plan["next_main_before"],attempt=1)
        record=dict(schema="kws-v7-real-snapshot-custody-v1",candidate="MERO",source_run=source,
                    workflow_path=custody.WORKFLOW,job_id=202,job_name="custody",training_executed=False,
                    optimizer_updates=0,product_promotion_allowed=False)
        meta=dict(id=303,name="v7-train-dev-mero-101",size_in_bytes=100,digest="sha256:"+"c"*64,
                  workflow_run={"id":101,"head_sha":env["GITHUB_SHA"]})
        return record,meta,api

    def test_snapshot_origin_requires_real_successful_custody_job(self):
        record,meta,api=self.completed_fixture()
        self.assertEqual(handoff.source_identity(meta,record,"MERO",api=api.__getitem__)["id"],303)
        for field,value in (("run_attempt",2),("name","some-other-job"),("conclusion","failure"),("head_sha","f"*40)):
            changed=copy.deepcopy(api);changed["/actions/jobs/202"][field]=value
            with self.subTest(field=field),self.assertRaisesRegex(ValueError,"SUCCESSFUL_ACTUAL_CUSTODY_JOB"):
                handoff.source_identity(meta,record,"MERO",api=changed.__getitem__)

    def test_candidate_artifact_rejects_full_packet_and_reserved_roles_before_pcm(self):
        for attack in (None,"full-packet","reserved-role"):
            with self.subTest(attack=attack),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);fixture=training_fixtures.V7TrainingPlanTests()
                manifest,_,_=fixture.make_snapshot(root/"publish/snapshot")
                write(root/"publish/CUSTODY.json",{"fixture_only":True})
                write(root/"publish/TRAINING_CONFIRMATION.json",{"fixture_only":True})
                if attack=="full-packet":
                    (root/"publish/RAW_LOGITS.f32").write_bytes(b"not-read")
                elif attack=="reserved-role":
                    manifest["rows"][0]["role"]="locked-test"
                    write(root/"publish/snapshot/MANIFEST.json",manifest)
                archive=root/"candidate.zip"
                with zipfile.ZipFile(archive,"w") as target:
                    for path in sorted((root/"publish").rglob("*")):
                        if path.is_file():target.write(path,path.relative_to(root/"publish").as_posix())
                if attack:
                    with self.assertRaises(ValueError):handoff.extract_snapshot(archive,root/"out","VOSEN")
                    self.assertFalse((root/"out").exists())
                else:
                    self.assertEqual(handoff.extract_snapshot(archive,root/"out","VOSEN"),{"fixture_only":True})

    def test_release_does_not_require_an_unqualified_candidate(self):
        ready=training_fixtures.V7TrainingPlanTests().ready_plan_fixture(("MERO",))
        release=ready["research_release"]
        record=dict(source_run=ready["source_bundle"]["source_run"],source_plan_sha256=ready["source_plan_sha256"],
                    source_bundle=ready["source_bundle"],qualified_candidates=["MERO"],snapshot_sha256=release["snapshots"]["MERO"],
                    **{key:release[key] for key in ("final_ipa","packet_files_sha256","runtime_mode","tts_binary_sha256","confirmation_receipt_sha256")})
        actual=handoff.release_from_records(custody.trainer.load_plan(),{"MERO":record},"3"*40)
        self.assertEqual(set(actual["research_release"]["snapshots"]),{"MERO"})
        record["qualified_candidates"]=[]
        with self.assertRaisesRegex(ValueError,"QUALIFIED_CANDIDATE_ROSTER"):
            handoff.release_from_records(custody.trainer.load_plan(),{"MERO":record},"3"*40)

    def test_invalid_source_job_is_rejected_before_any_snapshot_pcm_read(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            plan=training_fixtures.V7TrainingPlanTests().ready_plan_fixture(("MERO",))
            record,meta,api=self.completed_fixture()
            record["snapshot_sha256"]=plan["research_release"]["snapshots"]["MERO"]
            plan["source_bundle"]["source_run"]=record["source_run"]
            source=root/"source.zip"
            raw=custody.trainer.canonical(record)+b"\n"
            with zipfile.ZipFile(source,"w") as target:
                target.writestr("CUSTODY.json",raw)
                target.writestr("snapshot/audio/never-opened.pcm",b"fixture-must-remain-unread")
            meta.update(size_in_bytes=source.stat().st_size,digest="sha256:"+custody.file_pin(source)["sha256"])
            pin=handoff.source_identity(meta,record,"MERO",api=api.__getitem__)|{"custody_sha256":custody.sha(raw)}
            plan_path=root/"plan.json";plan_sha=write(plan_path,plan)
            binding=root/"binding.json"
            write(binding,dict(schema="kws-v7-real-training-artifacts-v1",enabled=True,pipeline_commit="b"*40,
                code_pins={name:custody.sha(name.encode()) for name in handoff.CODE_FILES},
                training_plan_sha256=plan_sha,artifacts={"MERO":pin}))
            api["/actions/jobs/202"]["conclusion"]="failure"
            original_identity=handoff.source_identity
            args=SimpleNamespace(plan=plan_path,binding=binding,candidate="MERO",work=root/"work",output=root/"model")
            opened=[]
            original_read=zipfile.ZipFile.read
            def metadata_only_read(archive,member,*values,**keywords):
                name=member.filename if isinstance(member,zipfile.ZipInfo) else member
                opened.append(name)
                self.assertEqual(name,"CUSTODY.json","PCM must remain unopened until source API identity passes")
                return original_read(archive,member,*values,**keywords)
            with patch.object(custody.trainer,"guard",return_value={}), \
                 patch.object(custody,"published_code"), \
                 patch.object(handoff,"artifact_metadata",return_value=meta), \
                 patch.object(handoff,"download_artifact",side_effect=lambda _id,destination,_pin:handoff.shutil.copyfile(source,destination)), \
                 patch.object(handoff,"source_identity",side_effect=lambda *values:original_identity(*values,api=api.__getitem__)), \
                 patch.object(zipfile.ZipFile,"read",metadata_only_read), \
                 patch.dict(handoff.os.environ,{"GITHUB_WORKFLOW_REF":custody.REPO+"/"+handoff.WORKFLOW+"@refs/heads/main"}), \
                 self.assertRaisesRegex(ValueError,"SUCCESSFUL_ACTUAL_CUSTODY_JOB"):
                handoff.train(args)
            self.assertEqual(opened,["CUSTODY.json"])
            self.assertFalse((root/"work/candidate").exists())
            self.assertFalse((root/"model").exists())


if __name__=="__main__":unittest.main()
