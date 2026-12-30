"""Local anchor from all minimum-edit alignments, never forced-label evidence."""
import numpy as np

def unique_matches(expected,observed):
 m,n=len(expected),len(observed);d=np.zeros((m+1,n+1),int);d[:,0]=np.arange(m+1);d[0,:]=np.arange(n+1)
 for i in range(1,m+1):
  for j in range(1,n+1):d[i,j]=min(d[i-1,j]+1,d[i,j-1]+1,d[i-1,j-1]+(expected[i-1]!=observed[j-1]))
 # Back-traverse every edge lying on minimum cost paths. Each expected symbol observes matches, substitutions or deletions.
 seen=set();stack=[(m,n)];choices=[set()for _ in expected]
 while stack:
  i,j=stack.pop()
  if (i,j)in seen:continue
  seen.add((i,j))
  if i and d[i,j]==d[i-1,j]+1:choices[i-1].add(None);stack.append((i-1,j))
  if j and d[i,j]==d[i,j-1]+1:stack.append((i,j-1))
  if i and j and d[i,j]==d[i-1,j-1]+(expected[i-1]!=observed[j-1]):
   choices[i-1].add(j-1 if expected[i-1]==observed[j-1]else None);stack.append((i-1,j-1))
 return [next(iter(c))if len(c)==1 and None not in c else None for c in choices]

def supported_slot(expected,observed,start,end):
 hits=unique_matches(expected,observed);match=hits[start:end]
 if not match or any(v is None for v in match) or match!=list(range(match[0],match[0]+len(match))):return None
 # At least one unambiguous matching symbol in each existing side within two expected symbols.
 if start and not any(v is not None for v in hits[max(0,start-2):start]):return None
 if end<len(expected) and not any(v is not None for v in hits[end:end+2]):return None
 return match[0],match[-1]+1
