"""Deterministic order-preserving maximum-cardinality/minimum absolute-delay event matching.
Each callback and intended event can be used once. Fixed equal-width timing collars."""
def match_events(clocks,ends,early=3200,late=8000):
    clocks=list(map(int,clocks));ends=list(map(int,ends))
    if early<0 or late<0 or clocks!=sorted(clocks) or ends!=sorted(ends):raise ValueError('event ordering/collar')
    n,m=len(clocks),len(ends)
    dp=[[(0,0)]*(m+1) for _ in range(n+1)];take=[[0]*(m+1)for _ in range(n+1)]
    # Maximizes cardinality, then minimizes sum(abs(delay)). Equal-time tie stable by priority.
    for i in range(1,n+1):
        for j in range(1,m+1):
            v=dp[i-1][j];op=1
            if dp[i][j-1]>v:v=dp[i][j-1];op=2
            d=clocks[i-1]-ends[j-1]
            if -early<=d<=late:
                a,b=dp[i-1][j-1];w=(a+1,b-abs(d))
                if w>=v:v=w;op=3
            dp[i][j]=v;take[i][j]=op
    pairs=[];i,j=n,m
    while i and j:
        op=take[i][j]
        if op==3:pairs.append((i-1,j-1));i-=1;j-=1
        elif op==1:i-=1
        else:j-=1
    return pairs[::-1]
