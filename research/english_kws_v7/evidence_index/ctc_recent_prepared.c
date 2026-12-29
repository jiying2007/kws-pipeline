#include "ctc_recent_prepared.h"
#include <math.h>
#include <string.h>
#include <stdint.h>
size_t kws_recent_prepared_scratch_bytes(void) { return sizeof(kws_recent_scratch); }
int kws_recent_completion_prepared(const double *x, size_t T, size_t raw, const uint16_t *q,
                          size_t M, size_t last, uint16_t epsilon, kws_recent_scratch *s, double *out) {
    if (!x || !q || !s || !out || !T || raw < 2 || raw > KWS_RECENT_MAX_RAW ||
        epsilon>=raw || !M || M > KWS_RECENT_MAX_QUERY || !last || T > SIZE_MAX/(raw+1)) return -1;
    uint16_t seq[KWS_RECENT_MAX_QUERY], uniq[KWS_RECENT_MAX_QUERY];
    size_t nuniq=0;
    for (size_t i=0;i<M;i++) {
        if (!q[i] || q[i]>=raw || q[i]==epsilon) return -1;
        size_t k=0;
        while(k<nuniq && uniq[k]!=q[i]) k++;
        if(k==nuniq) uniq[nuniq++]=q[i];
        seq[i]=(uint16_t)(k+1);
    }
    size_t C=nuniq+(epsilon?3:2), E=epsilon?C-2:SIZE_MAX;
    for(size_t k=0;k<raw;k++) s->raw_map[k]=(uint16_t)(C-1);
    s->raw_map[0]=0;if(epsilon)s->raw_map[epsilon]=(uint16_t)E;
    for(size_t k=0;k<nuniq;k++) s->raw_map[uniq[k]]=(uint16_t)(k+1);
    /* KMP transition for proper-prefix state; completion falls back to the
       longest proper suffix, enabling future repeated or overlapping events. */
    for(size_t st=0;st<M;st++) for(size_t c=1;c<C;c++) {
        if(c==E) {s->hit[st][c]=0;s->dest[st][c]=(uint8_t)st;continue;}
        uint16_t tmp[KWS_RECENT_MAX_QUERY];
        for(size_t k=0;k<st;k++) tmp[k]=seq[k];
        tmp[st]=(uint16_t)c;
        s->hit[st][c]=(uint8_t)(st+1==M && memcmp(tmp,seq,M*sizeof(uint16_t))==0);
        size_t k=st+1<M?st+1:M-1;
        while(k && memcmp(tmp+st+1-k,seq,k*sizeof(uint16_t))!=0) k--;
        s->dest[st][c]=(uint8_t)k;
    }
    memset(s->d,0,sizeof(s->d));s->d[0][0][0]=1;
    double accepted=0;
    size_t start=T>last?T-last:0,cur=0;
    for(size_t t=0;t<T;t++) {
        const double *row=x+t*(raw+1);
        double p[KWS_RECENT_MAX_CLASSES]={0},norm=row[raw];
        if (!isfinite(norm) || norm<=0.) return -1;
        for (size_t k=0;k<raw;k++) {
            double v=row[k]; if (!isfinite(v)||v<0.) return -1;
            p[s->raw_map[k]]+=v;
        }
        for(size_t k=0;k<C;k++)p[k]/=norm;
        size_t nxt=cur^1;memset(s->d[nxt],0,sizeof(s->d[nxt]));
        for(size_t st=0;st<M;st++) {
            double v=0;for(size_t k=0;k<C;k++)v+=s->d[cur][st][k];
            s->d[nxt][st][0]+=v*p[0];
            for(size_t k=1;k<C;k++) {
                s->d[nxt][st][k]+=s->d[cur][st][k]*p[k];
                double b=(v-s->d[cur][st][k])*p[k];if(b<0)b=0;
                if(t>=start && s->hit[st][k])accepted+=b;
                else s->d[nxt][s->dest[st][k]][k]+=b;
            }
        }
        cur=nxt;
    }
    double rem=0;for(size_t st=0;st<M;st++)for(size_t k=0;k<C;k++)rem+=s->d[cur][st][k];
    if(!isfinite(accepted)||fabs(accepted+rem-1.)>1e-8)return -1;
    *out=accepted<0?0:accepted>1?1:accepted;return 0;
}

int kws_recent_prepare(const float *logp,size_t T,size_t raw,double *out) {
    if(!logp||!out||!T||raw<2||raw>KWS_RECENT_MAX_RAW||T>SIZE_MAX/(raw+1))return -1;
    for(size_t t=0;t<T;t++) {
        const float *row=logp+t*raw;double *dest=out+t*(raw+1);float mx=row[0];
        if(!isfinite(mx))return -1;
        for(size_t k=1;k<raw;k++){if(!isfinite(row[k]))return -1;if(row[k]>mx)mx=row[k];}
        double norm=0.;
        for(size_t k=0;k<raw;k++){double v=exp((double)row[k]-mx);dest[k]=v;norm+=v;}
        dest[raw]=norm;
    }
    return 0;
}
