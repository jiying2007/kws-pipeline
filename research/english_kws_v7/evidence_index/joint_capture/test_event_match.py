import itertools,random,unittest
from event_match import match_events
class Test(unittest.TestCase):
 def test_overlap(self):
  self.assertEqual(match_events([950,1150],[900,1000],200,500),[(0,0),(1,1)])
 def test_duplicate(self):
  a=match_events([100,110,120],[110],20,20);self.assertEqual(a,[(1,0)])
 def test_no_match(self):
  self.assertEqual(match_events([0],[100],10,10),[])
 def test_exhaustive(self):
  rng=random.Random(1295)
  for _ in range(100):
   a=sorted(rng.sample(range(30),rng.randint(0,5)));b=sorted(rng.sample(range(30),rng.randint(0,5)))
   best=(0,0)
   for n in range(1,min(len(a),len(b))+1):
    for i in itertools.combinations(range(len(a)),n):
     for j in itertools.combinations(range(len(b)),n):
      for jj in itertools.permutations(j):
       d=[a[x]-b[y]for x,y in zip(i,jj)]
       if all(-4<=t<=7 for t in d):best=max(best,(n,-sum(abs(t)for t in d)))
   got=match_events(a,b,4,7);self.assertEqual((len(got),-sum(abs(a[i]-b[j])for i,j in got)),best)
if __name__=='__main__':unittest.main()
