"""Convert free byte-pair token text and time supports into approximate word spans."""
import re,math
def word_spans(tokens,times,durations,sample_rate=16000):
    if not(len(tokens)==len(times)==len(durations))or not tokens:raise ValueError('token timing shape')
    text='';idx=[]
    for i,s in enumerate(tokens):
     if not isinstance(s,str)or not math.isfinite(times[i])or not math.isfinite(durations[i])or times[i]<0 or durations[i]<0:raise ValueError('invalid time')
     text+=s;idx.extend([i]*len(s))
    out=[]
    for m in re.finditer(r"[A-Za-z]+(?:'[A-Za-z]+)?",text):
     a,b=idx[m.start()],idx[m.end()-1]
     out.append(dict(word=m[0].lower(),start=round(times[a]*sample_rate),end=round((times[b]+durations[b])*sample_rate)))
    return out
