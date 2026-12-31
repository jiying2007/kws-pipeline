"""Fixture only: exact main scorer semantics, not audio/board qualification."""
import json,hashlib,subprocess,unittest,sys
from pathlib import Path
P=Path(__file__).resolve().parent
MAIN=P/'pinned_main'
def verify_pins():
    manifest=json.loads((P/'pins.json').read_text())
    if manifest['main_sha']!='6d61f15b1b9898f27c29a2e86303d8f8624db8a6':raise ValueError('main pin drift')
    for rel,record in manifest['files'].items():
        raw=(MAIN/rel).read_bytes();gid=hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()
        if gid!=record['git_blob'] or hashlib.sha256(raw).hexdigest()!=record['sha256'] or len(raw)!=record['bytes']:raise ValueError('pinned file drift '+rel)
verify_pins()
sys.path[:0]=[str(MAIN/'tests'),str(MAIN/'research/english_kws_v7')]
from test_english_kws_v7_industry_metrics import fixture
import industry_metrics as v3
import score_device_callbacks as device
from score_events import percentile as linear_rank

def sample_callbacks(raw,stream_samples):
    """Fail closed, never deduplicate distinct real event IDs by coordinate."""
    if not isinstance(raw,list):raise ValueError('raw callback list required')
    ids=set();out=[]
    for i,row in enumerate(raw):
        if type(row.get('sequence')) is not int or row['sequence']!=i or not isinstance(row.get('event_id'),str) or not row['event_id'] or row['event_id'] in ids:raise ValueError('raw callback identity/order')
        ids.add(row['event_id']);out.append(row['sample'])
    return v3.event_list(out,stream_samples)

def measure():
    d,r=fixture()
    # Distinct lane events, one actual synthetic arbitration result.
    r['lanes']['MERO']['streams']['s0']=[1000];r['lanes']['VOSEN']['streams']['s0']=[1000];r['system']['streams']['s0']=[1000]
    end=16000; r['lanes']['MERO']['clips']['pM0']=[end-1440,end+160]
    a=v3.evaluate(d,r)
    # Raw identities with equal coordinate must fail in the current sample schema.
    raw=[dict(sequence=i,event_id=f'cb-{i}',sample=1000)for i in range(2)]
    try:sample_callbacks(raw,32000)
    except ValueError as e:collision=str(e)
    else:raise ValueError('collision silently accepted')
    r['system']['streams']['s0']=[1000,1000]
    try:v3.evaluate(d,r)
    except ValueError as e:system_collision=str(e)
    else:raise ValueError('system multiplicity silently accepted')
    word=device.WORDS[0];base=dict(start_ns=0,source_end_ns=200*device.MS,stop_ns=1000*device.MS,alignment='gpio',clock_id='fixture')
    def row(offsets):
        return dict(base,callbacks=[dict(sequence=i,callback_ns=(200+o)*device.MS,clock_id='fixture',keyword_id=device.CANDIDATES[word][1])for i,o in enumerate(offsets)])
    result=device.measure_trial(row([-90,10]),word,word)
    same=device.measure_trial(row([10,10]),word,word)
    ranks=[490]*19+[700]
    return dict(
       synthetic=dict(lane_events={k:a['lanes'][k]['continuous_unintended']['events']for k in v3.KEYS},
          system_events=a['system_continuous_unintended']['events'],
          earliest_ms=a['lanes']['MERO']['p95_latency_samples']/16,
          extra_target_events=a['lanes']['MERO']['extra_target_clip_events'],
          numeric_all_checks=a['numeric_all_checks'],promotion_allowed=a['promotion_allowed']),
       sample_collision=dict(raw_count=len(raw),raw_ids=[r['event_id']for r in raw],export_error=collision,scorer_error=system_collision),
       device_fixture=dict(closest_ms=result['latency_ns']/device.MS,duplicates=result['duplicates'],same_timestamp_callbacks=same['callbacks'],same_timestamp_duplicates=same['duplicates']),
       percentile_fixture=dict(n=len(ranks),nearest_ms=v3.percentile(ranks,.95),linear_ms=linear_rank(ranks,.95)),
       scopes=dict(synthetic_design=v3.DESIGN,synthetic_replay=v3.REPLAY,synthetic_sample_rate=v3.RATE,room_schemas=device.SCHEMAS,acceptance='NOT_RUN',candidate='NONE',fixture_only=True))

class Preflight(unittest.TestCase):
 def test_arbitration(self):
  a=measure()['synthetic'];self.assertEqual(a['lane_events'],dict(MERO=1,VOSEN=1));self.assertEqual(a['system_events'],1);self.assertFalse(a['promotion_allowed'])
 def test_timestamp_collision(self):
  a=measure();self.assertEqual(a['sample_collision']['raw_count'],2);self.assertIn('duplicate',a['sample_collision']['export_error']);self.assertIn('duplicate',a['sample_collision']['scorer_error']);self.assertEqual(a['device_fixture']['same_timestamp_callbacks'],2);self.assertEqual(a['device_fixture']['same_timestamp_duplicates'],1)
 def test_latency_definitions(self):
  a=measure();self.assertEqual(a['synthetic']['earliest_ms'],-90);self.assertEqual(a['synthetic']['extra_target_events'],1);self.assertEqual(a['device_fixture']['closest_ms'],10);self.assertEqual(a['device_fixture']['duplicates'],1);self.assertEqual(a['percentile_fixture']['nearest_ms'],490);self.assertAlmostEqual(a['percentile_fixture']['linear_ms'],500.5)
 def test_identity_order(self):
  with self.assertRaisesRegex(ValueError,'identity/order'):sample_callbacks([dict(sequence=1,event_id='a',sample=4)],20)
  with self.assertRaisesRegex(ValueError,'identity/order'):sample_callbacks([dict(sequence=0,event_id='a',sample=4),dict(sequence=1,event_id='a',sample=5)],20)
  self.assertEqual(sample_callbacks([dict(sequence=0,event_id='a',sample=4),dict(sequence=1,event_id='b',sample=5)],20),[4,5])
if __name__=='__main__':
 a=measure();pins=json.loads((P/'pins.json').read_text());a.update(main_sha=pins['main_sha'],research_sha=pins['research_sha']);(P/'aggregate.json').write_text(json.dumps(a,indent=2)+'\n');unittest.main()
