"""Exact distinct lower-case word-start token ID paths, no audio-driven vocabulary."""
from functools import lru_cache
import math
def enumerate_paths(word,tokens,blank):
 if not word or not word.isascii() or not word.isalpha() or word.lower()!=word:raise ValueError('literal lowercase word only')
 s='▁'+word
 pieces=[(i,p)for i,p in sorted(tokens.items())if i!=blank and p and not p.startswith('<')]
 @lru_cache(None)
 def walk(k):
  if k==len(s):return ((),)
  return tuple((i,)+tail for i,p in pieces if s.startswith(p,k)for tail in walk(k+len(p)))
 out=tuple(sorted(set(walk(0)),key=lambda x:(len(x),x)))
 if not out or not all(''.join(tokens[i]for i in path)==s for path in out):raise ValueError('path coverage')
 return out
def logsum(xs):
 m=max(xs)
 return m+math.log(sum(math.exp(x-m)for x in xs))if math.isfinite(m)else m
def aggregate(paths,masses):
 if len(paths)!=len(masses) or not paths or len(set(paths))!=len(paths):raise ValueError('invalid distinct paths')
 n=len(paths[0]);return dict(single=masses[0],tied=max(x for p,x in zip(paths,masses)if len(p)==n),all_max=max(masses),all_sum=logsum(masses))
def whole_spans(ids,frames,durs,tokens,final_closed=True):
 """Literal word-start segmentation. Closed only at next word start or known full utterance end."""
 if not(len(ids)==len(frames)==len(durs)):raise ValueError('shape')
 out=[];start=0
 def emit(i,j,closed):
  if i==j:return
  piece=''.join(tokens[k]for k in ids[i:j]);left=piece.startswith('▁')
  out.append(dict(surface=piece.removeprefix('▁'),ids=list(ids[i:j]),first=i,last=j,start=frames[i],end=max(t+max(1,d)for t,d in zip(frames[i:j],durs[i:j])),left=left,right=closed))
 for i,k in enumerate(ids):
  if tokens[k].startswith('▁')and i>start:emit(start,i,True);start=i
 emit(start,len(ids),final_closed)
 return out
def complete_in_window(spans,frames,a,b,word):
 return any(s['left']and s['right']and s['surface']==word and all(a<=t<b for t in frames[s['first']:s['last']])for s in spans)
