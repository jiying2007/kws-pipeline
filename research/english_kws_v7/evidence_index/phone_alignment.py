"""Deterministic edit alignment for per-phone error diagnosis."""
def align(ref,hyp):
    ref=list(ref);hyp=list(hyp);n,m=len(ref),len(hyp);d=[[0]*(m+1)for _ in range(n+1)]
    for i in range(n+1):d[i][0]=i
    for j in range(m+1):d[0][j]=j
    for i in range(1,n+1):
        for j in range(1,m+1):d[i][j]=min(d[i-1][j-1]+(ref[i-1]!=hyp[j-1]),d[i-1][j]+1,d[i][j-1]+1)
    i,j=n,m;out=[]
    while i or j:
        if i and j and d[i][j]==d[i-1][j-1]+(ref[i-1]!=hyp[j-1]):
            out.append((int(ref[i-1]),int(hyp[j-1]),'match'if ref[i-1]==hyp[j-1]else'sub'));i-=1;j-=1
        elif i and d[i][j]==d[i-1][j]+1:out.append((int(ref[i-1]),None,'del'));i-=1
        else:out.append((None,int(hyp[j-1]),'ins'));j-=1
    return d[n][m],out[::-1]
