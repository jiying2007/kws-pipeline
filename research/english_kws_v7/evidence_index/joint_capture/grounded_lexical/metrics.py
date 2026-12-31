import re
def words(s):return re.findall(r"[a-z]+(?:'[a-z]+)?",s.lower())
def evidence(pred,expected,foil):
 p,e,f=map(words,(pred,expected,foil));j=[i for i,(a,b)in enumerate(zip(e,f))if a!=b]
 if len(e)!=len(f)or len(j)!=1:raise ValueError('body contract')
 i=j[0];anchored=len(p)==len(e)and p[:i]==e[:i]and p[i+1:]==e[i+1:]
 return dict(sentence_exact=p==e,body_correct=anchored and p[i]==e[i],body_foil=anchored and p[i]==f[i],carrier_anchored=anchored,body_unscored=not anchored,strict_other=anchored and p[i]not in(e[i],f[i]),unique_body=p.count(e[i])==1 and f[i]not in p,unique_foil=p.count(f[i])==1 and e[i]not in p)
def free_word_spans(ids,tokens,blank,separator='|',stride=320,rf=400):
    """Free collapsed CTC tokens, approximate input frame supports, no text prompt."""
    runs=[];last=None
    for i,k in enumerate(ids):
     k=int(k)
     if k!=last:
      if k!=blank:runs.append([tokens[k],i,i+1])
     elif k!=blank:runs[-1][2]=i+1
     last=k
    result=[];cur=[]
    def flush():
     if cur:
      result.append(dict(word=''.join(q[0]for q in cur).lower(),start=cur[0][1]*stride,end=(cur[-1][2]-1)*stride+rf));cur.clear()
    for q in runs:
     if q[0]==separator:flush()
     elif len(q[0])==1 and q[0].isalpha():cur.append(q)
     else:flush()
    flush();return result
def located(spans,word,reference):
    q=[r for r in spans if r['word']==word]
    if len(q)!=1:return False
    a,b=q[0]['start'],q[0]['end'];x,y=reference
    return max(0,min(b,y)-max(a,x))/max(1,min(b-a,y-x))>=.5 and x-320<=(a+b)/2<=y+320
