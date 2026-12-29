"""Programmatic fixtures: no model/corpus acceptance evidence."""
import copy
import hashlib
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"research"/"english_kws_v7"))
from industry_metrics import evaluate, raw_digest, KEYS, DESIGN, REPLAY

def h(x):return hashlib.sha256(str(x).encode()).hexdigest()
def fixture(small=True):
    n=1 if small else 96
    clips=[]; lanes={k:{"clips":{},"streams":{},"rate_assessment":{"method":"independent_constant_rate","review_sha256":h("rate"+k)}}for k in KEYS}
    def add(i,m,v,actual=None,events=None,missing=False):
        r={"id":i,"family":"family-"+i,"source":"synthetic-a","stratum":"near" if "near" in i else "other","scene":"quiet",
           "planned":dict(zip(KEYS,(m,v))),"actual":dict(zip(KEYS,actual or (m,v))),"samples":None if missing else 32000,
           "pcm_sha256":None if missing else h("pcm"+i),"acoustic_review_sha256":h("review"+i),
           "word_end_sample":None if missing else 16000}
        clips.append(r)
        for k in KEYS:lanes[k]["clips"][i]=None if missing else list((events or {}).get(k,[]))
    for i in range(n):
        add("pM"+str(i),"TARGET","OTHER_WAKE",events={"MERO":[19200]})
        add("pV"+str(i),"OTHER_WAKE","TARGET",events={"VOSEN":[19200]})
        add("nearM"+str(i),"NEAR_DISTINCT","OPEN")
        add("nearV"+str(i),"OPEN","NEAR_DISTINCT")
    add("homophone","EQUIVALENT","OPEN",events={"MERO":[16000]})
    streams=[{"id":"s"+str(i),"mother_sha256":h("mother"+str(i)),"samples":16000*3600,"kind":"synthetic_continuous",
              "source_family":"stream-"+str(i),"scene":"quiet","negative_intent_review_sha256":h("negative"+str(i))} for i in range(1 if small else 40)]
    for k in KEYS:lanes[k]["streams"]={r["id"]:[] for r in streams}
    d={"schema":DESIGN,"scope":"synthetic_locked","annotation_review_sha256":h("review"),
       "split_review_sha256":h("split"),"corpus_manifest_sha256":h("corpus"),"calibration_lock_sha256":h("cal"),"scenes":["quiet"],"packs":{k:h("pack"+k)for k in KEYS},"working_points":{k:h("point"+k)for k in KEYS},
       "near_strata":{k:["near"]for k in KEYS},"system_binding_sha256":h("system"),"clips":clips,"streams":streams}
    r={"schema":REPLAY,"packs":d["packs"].copy(),"working_points":d["working_points"].copy(),"design_sha256":raw_digest(d),
       "lanes":lanes,"system":{"binding_sha256":h("system"),"streams":{s["id"]:[]for s in streams},
       "rate_assessment":{"method":"independent_constant_rate","review_sha256":h("system rate")}}}
    return d,r
def reseal(d,r):r["design_sha256"]=raw_digest(d)

class IndustryMetricsTests(unittest.TestCase):
    def test_equivalence_not_near(self):
        d,r=fixture();a=evaluate(d,r)["lanes"]["MERO"];self.assertEqual(a["equivalent_diagnostic"]["triggered"],1);self.assertEqual(a["near_distinct"]["near"]["affected_trials"],0);self.assertEqual(a["frr_confirmed"]["trials"],1)
    def test_equivalent_variation_as_intended_positive(self):
        d,r=fixture();d["clips"][0]["actual"]["MERO"]="EQUIVALENT";reseal(d,r)
        a=evaluate(d,r)["lanes"]["MERO"];self.assertEqual(a["hits"],1);self.assertEqual(a["confirmed"],1)
    def test_equivalent_in_unintended_stream_counts(self):
        d,r=fixture();r["lanes"]["MERO"]["streams"]["s0"]=[1000];r["system"]["streams"]["s0"]=[1000]
        z=evaluate(d,r);self.assertEqual(z["lanes"]["MERO"]["continuous_unintended"]["events"],1);self.assertEqual(z["system_continuous_unintended"]["events"],1)
    def test_unknown_near_not_benign(self):
        d,r=fixture();a=next(v for v in d["clips"]if v["id"]=="nearM0");a["actual"]["MERO"]="UNKNOWN";r["lanes"]["MERO"]["clips"]["nearM0"]=[1000];reseal(d,r)
        z=evaluate(d,r)["lanes"]["MERO"];self.assertEqual(z["near_distinct"]["near"]["planned"],1);self.assertEqual(z["near_distinct"]["near"]["trials"],0);self.assertEqual(z["unknown_diagnostic"]["triggered"],1);self.assertFalse(z["numeric_checks"]["near_distinct"])
    def test_failed_target_planned_denominator(self):
        d,r=fixture();a=d["clips"][0];a.update(samples=None,pcm_sha256=None,word_end_sample=None,actual=dict.fromkeys(KEYS,"UNAVAILABLE"))
        for k in KEYS:r["lanes"][k]["clips"][a["id"]]=None
        reseal(d,r);z=evaluate(d,r)["lanes"]["MERO"];self.assertEqual(z["planned"],1);self.assertEqual(z["confirmed"],0);self.assertEqual(z["planned_recall"],0);self.assertIsNone(z["frr_confirmed"]["rate"])
    def test_full_fixture_numeric_not_qualification(self):
        d,r=fixture(False);z=evaluate(d,r);self.assertTrue(z["numeric_all_checks"]);self.assertFalse(z["promotion_allowed"]);self.assertFalse(z["source_qualification_verified"]);self.assertEqual(z["product_acceptance"],"NOT_ESTABLISHED")
    def test_nonzero_near_allowed_under_existing_cap(self):
        d,r=fixture(False)
        for i in range(4):r["lanes"]["MERO"]["clips"]["nearM"+str(i)]=[17000]
        z=evaluate(d,r);self.assertTrue(z["lanes"]["MERO"]["numeric_checks"]["near_distinct"]);self.assertEqual(z["lanes"]["MERO"]["near_distinct"]["near"]["affected_trials"],4)
        r["lanes"]["MERO"]["clips"]["nearM4"]=[17000];self.assertFalse(evaluate(d,r)["lanes"]["MERO"]["numeric_checks"]["near_distinct"])
    def test_zero_short_exposure_not_pass(self):
        d,r=fixture();z=evaluate(d,r)["lanes"]["MERO"]["continuous_unintended"];self.assertAlmostEqual(z["upper"],3.688879454,places=6);self.assertFalse(z["bound_met"])
    def test_no_system_no_system_pass(self):
        d,r=fixture(False);del r["system"];z=evaluate(d,r);self.assertIsNone(z["system_continuous_unintended"]);self.assertFalse(z["numeric_all_checks"])
    def test_label_freeze_and_model_binding(self):
        d,r=fixture();d["clips"][0]["actual"]["MERO"]="UNKNOWN"
        with self.assertRaisesRegex(ValueError,"unfrozen"):evaluate(d,r)
        d,r=fixture();r["working_points"]["MERO"]=h("changed")
        with self.assertRaisesRegex(ValueError,"drift"):evaluate(d,r)
    def test_wrong_source_and_duplicate(self):
        d,r=fixture();d["scope"]="natural_locked";reseal(d,r)
        with self.assertRaisesRegex(ValueError,"synthetic exposure"):evaluate(d,r)
        d,r=fixture();d["streams"][0]["mother_sha256"]=d["clips"][0]["pcm_sha256"];reseal(d,r)
        with self.assertRaisesRegex(ValueError,"overlapping"):evaluate(d,r)
    def test_missing_stratum_cannot_pass(self):
        d,r=fixture(False);d["near_strata"]["MERO"].append("another");reseal(d,r);self.assertFalse(evaluate(d,r)["lanes"]["MERO"]["numeric_checks"]["near_distinct"])
    def test_rate_assumption_unknown(self):
        d,r=fixture(False);r["lanes"]["MERO"]["rate_assessment"]["method"]="undetermined"
        a=evaluate(d,r)["lanes"]["MERO"]["continuous_unintended"];self.assertIsNone(a["upper"]);self.assertFalse(a["bound_met"])
    def test_scene_report_and_model_latency(self):
        d,r=fixture(False);d["scenes"].append("far");reseal(d,r)
        a=evaluate(d,r)["lanes"]["MERO"];self.assertIsNone(a["scene_counts"]["far"]["frr"]["rate"]);self.assertEqual(a["continuous_unintended"]["by_scene"]["far"]["hours"],0);self.assertFalse(a["numeric_checks"]["registered_scene_coverage"])
        r["lanes"]["MERO"]["clips"]["pM0"]=[30000];a=evaluate(d,r)["lanes"]["MERO"];self.assertEqual(a["extra_target_clip_events"],1);self.assertEqual(a["hits"],95)
    def test_pooled_pass_not_condition_qualification(self):
        d,r=fixture(False);d["scenes"].append("far")
        for a in d["clips"]:
            if a["id"] in ("pM0","pV0"):a["scene"]="far"
        d["streams"][0]["scene"]="far"
        r["lanes"]["MERO"]["clips"]["pM0"]=[]
        r["lanes"]["VOSEN"]["clips"]["pV0"]=[]
        reseal(d,r);z=evaluate(d,r)
        self.assertTrue(z["numeric_all_checks"])
        self.assertEqual(z["numeric_scope"],"pooled_research_metrics_only")
        self.assertEqual(z["scene_qualification"],"NOT_ESTABLISHED")
        for k in KEYS:
            a=z["lanes"][k]["scene_counts"]["far"]
            self.assertEqual(a["frr"]["rate"],1.0)
            self.assertFalse(a["confirmed_trial_floor_met"])
            self.assertEqual(a["condition_qualification"],"NOT_ESTABLISHED")
    def test_missing_review_digest(self):
        d,r=fixture();del d["split_review_sha256"];reseal(d,r)
        with self.assertRaisesRegex(ValueError,"pinned annotation"):evaluate(d,r)
if __name__=="__main__":unittest.main()
