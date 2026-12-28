"""Reference-independent IPA→ARPAbet ambiguity lattice.
Report minimum edit over declared broad mappings and unique exact separately.
Not a native IPA ground truth, and no conflation of R/M, V/B, S/Z.
"""
from ipa_contract import canonical_ipa
PHONE={
'AA':('ɑ',),'AE':('æ',),'AH':('ʌ','ə','ɐ'),'AO':('ɔ',),'AW':('aʊ','ɑʊ'),'AY':('aɪ','ɑɪ','ai','ɑi'),
'B':('b',),'CH':('tʃ',),'D':('d',),'DH':('ð',),'EH':('ɛ',),'ER':('ɜ','ɜ˞','ə˞','ɜɹ','əɹ'),
'EY':('eɪ','ei'),'F':('f',),'G':('g',),'HH':('h',),'IH':('ɪ',),'IY':('i',),'JH':('dʒ',),'K':('k',),
'L':('l',),'M':('m',),'N':('n',),'NG':('ŋ',),'OW':('oʊ','ou'),'OY':('ɔɪ','ɔi'),'P':('p',),'R':('ɹ',),
'S':('s',),'SH':('ʃ',),'T':('t',),'TH':('θ',),'UH':('ʊ',),'UW':('u',),'V':('v',),'W':('w',),'Y':('j',),'Z':('z',),'ZH':('ʒ',)}
def edges(text,flap=False):
    x=canonical_ipa(text,True)
    m={k:list(v)for k,v in PHONE.items()}
    if flap:m['T'].append('ɾ');m['D'].append('ɾ')
    E=[]
    for i in range(len(x)):
        z=[(i+len(s),p)for p,vs in m.items() for s in vs if x.startswith(s,i)]
        # Explicit unknown when no mapping can consume the next codepoint.
        E.append(z or [(i+1,'<UNKNOWN>')])
    return x,E

def evaluate(text,reference,flap=False):
    q=tuple(p.rstrip('012')for p in reference)
    x,E=edges(text,flap);n=len(x);L=len(q);inf=10**9
    d=[[inf]*(L+1)for _ in range(n+1)];d[0][0]=0
    # Count complete label paths, cap at 2 to distinguish ambiguity.
    count=[0]*(n+1);count[0]=1
    for i in range(n+1):
        for j in range(L+1):
            v=d[i][j]
            if j<L:d[i][j+1]=min(d[i][j+1],v+1)
            if i<n:
                for k,p in E[i]:
                    d[k][j]=min(d[k][j],v+1)
                    if j<L:d[k][j+1]=min(d[k][j+1],v+(p!=q[j]))
        if i<n:
            for k,p in E[i]:count[k]=min(2,count[k]+count[i])
    return dict(errors=d[n][L],phones=L,exact=d[n][L]==0,unique_exact=d[n][L]==0 and count[n]==1,ambiguous=count[n]>1)
