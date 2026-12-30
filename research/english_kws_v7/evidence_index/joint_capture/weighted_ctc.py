"""Unigram weight on collapsed CTC phone strings, exact reference in log-space."""
import numpy as np
def denominator(probs,weights):
 p=np.asarray(probs,dtype=float);w=np.asarray(weights,dtype=float);a=np.zeros(len(w));a[0]=1;zlog=0.
 for row in p:
  total=a.sum();b=(a+(total-a)*w)*row;b[0]=total*row[0];z=b.sum()
  if z<=0:raise ValueError('impossible input')
  a=b/z;zlog+=np.log(z)
 return zlog
def raw_num(probs,query):
 p=np.asarray(probs,float);q=np.asarray(query,int);l=len(q);s=np.zeros(l*2+1,int);s[1::2]=q;a=np.zeros(len(s));a[0]=1;log=0.
 for row in p:
  b=a.copy();b[1:]+=a[:-1]
  for j in range(3,len(s),2):
   if s[j]!=s[j-2]:b[j]+=a[j-2]
  b*=row[s];z=b.sum()
  if not z:return -np.inf
  a=b/z;log+=np.log(z)
 v=a[-1]+a[-2];return log+np.log(v)if v>0 else -np.inf
def scores(probs,q,w):
 raw=raw_num(probs,q);den=denominator(probs,w);off=np.log(np.asarray(w)[q]).sum()
 return raw,raw+off,den
