import collections,itertools,json,unittest,numpy as np
from pathlib import Path
from eval_sequence import greedy,edit,hits,match
P=Path(__file__).resolve().parent
class Test(unittest.TestCase):
 def test_cells(self):
    d=json.loads((P/'selection.json').read_text());cells=set(itertools.product(('onset','medial','final'),(True,False),(True,False)));words=set();paths=set()
    for s,n in [('TRAIN',2),('CAL',1),('LOCKED',1)]:
        rr=[r for r in d['families']if r['split']==s];self.assertEqual(collections.Counter(tuple(r['cell'])for r in rr),{c:n for c in cells})
        for r in rr:
            for w,q in zip(r['words'],r['phones']):
                q=tuple(x.rstrip('012')for x in q);self.assertNotIn(w,words);self.assertNotIn(q,paths);words.add(w);paths.add(q)
                self.assertEqual(3<=len(q)<=4,r['cell'][1])
 def test_greedy(self):
    x=np.eye(40)[[1,1,39,1,2,2,39,3]]
    self.assertEqual(greedy(x),[(1,0,2),(1,3,4),(2,4,6),(3,7,8)])
 def test_edit(self):
    self.assertEqual(edit((1,2,3),(1,4,3)),1)
    self.assertEqual(edit((1,2),(1,2,3)),1)
 def test_hits(self):
    seq=[(1,0,2),(2,2,4),(1,6,8),(2,8,10)]
    self.assertEqual(hits(seq,[(1,2)]),[((1,2),0,4),((1,2),6,10)])
 def test_matching(self):
    self.assertEqual(match([((1,2),0,4),((1,2),1,5)],[((1,2),0,4)]),(1,1))
 def test_true_flite(self):
    from flite_native import Flite
    f=Flite();a,s,r=f.render('Mention vote once.','slt');b,t,r2=f.render('Mention vote once.','slt')
    self.assertEqual(r,r2);self.assertEqual(s,t);self.assertEqual(a.shape,b.shape);self.assertTrue(any(x[3]=='vote'for x in s))
    # Waveform can vary on rerender. The original PCM SHA is the evidence key.
    import hashlib
    f0={'first_sha':hashlib.sha256(a.tobytes()).hexdigest(),'second_sha':hashlib.sha256(b.tobytes()).hexdigest(),'same':bool(np.array_equal(a,b)),'max_lsb':int(np.max(np.abs(a.astype(int)-b.astype(int)))),'marks_equal':s==t}
    (P/'flite-replay.json').write_text(json.dumps(f0,indent=2)+'\n')
if __name__=='__main__':unittest.main()
