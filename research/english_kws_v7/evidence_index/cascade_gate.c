#include "cascade_gate.h"
#include <math.h>
#include <string.h>
size_t kws_cascade_gate_bytes(void){return sizeof(kws_cascade_gate);}
int kws_cascade_init(kws_cascade_gate *s,uint64_t num,uint64_t den,uint64_t burst,uint64_t sr,double floor,double ratio,double eps){
    if(!s||!num||!den||!burst||!sr||den>UINT64_MAX/sr||!isfinite(floor)||!isfinite(ratio)||!isfinite(eps)||floor<0||ratio<1||eps<=0)return -1;
    uint64_t unit=den*sr;if(burst>UINT64_MAX/unit)return -1;
    memset(s,0,sizeof(*s));s->rate=num;s->unit=unit;s->capacity=burst*unit;s->credit=s->capacity;s->floor=floor;s->ratio=ratio;s->epsilon=eps;return 0;
}
int kws_cascade_step(kws_cascade_gate *s,uint64_t stamp,uint64_t flow,const double *scores,size_t n,uint64_t *mask,int *call){
    if(!s||!scores||!mask||!call||!s->unit||!s->rate||!n||n>KWS_CASCADE_MAX_QUERY||stamp<=s->clock||s->credit>s->capacity)return -1;
    int same=s->has_flow&&s->flow==flow;if(same&&s->queries!=n)return -1;
    for(size_t i=0;i<n;i++)if(!isfinite(scores[i])||scores[i]<0)return -1;
    uint64_t m=0;
    for(size_t i=0;i<n;i++){
        const double old=same?s->previous[i]:0.;
        if(scores[i]>0&&scores[i]>=s->floor&&scores[i]>s->ratio*fmax(old,s->epsilon))m|=UINT64_C(1)<<i;
    }
    uint64_t dt=stamp-s->clock,room=s->capacity-s->credit;
    if(dt>room/s->rate)s->credit=s->capacity;else s->credit+=dt*s->rate;
    *call=m&&s->credit>=s->unit;
    if(*call){if(s->calls==UINT64_MAX)return -1;s->credit-=s->unit;s->calls++;}
    memcpy(s->previous,scores,n*sizeof(*scores));s->queries=n;s->flow=flow;s->has_flow=1;s->clock=stamp;*mask=m;return 0;
}
