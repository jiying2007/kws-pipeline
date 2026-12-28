#include "causal_peak_scheduler.h"
#include <math.h>
#include <string.h>
int kws_peak_init(kws_peak *g,kws_peak_query *q,size_t n,double floor,double drop,uint64_t wait,kws_peak_mode mode){
 if(!g||!q||!n||n>SIZE_MAX/sizeof(*q)||!isfinite(floor)||floor<0||!isfinite(drop)||drop<=0||drop>1||!wait||mode<KWS_PEAK_RISE||mode>KWS_PEAK_RETRY)return -1;
 g->q=q;g->n=n;g->floor=floor;g->drop=drop;g->tick=0;g->wait=wait;g->mode=mode;memset(q,0,n*sizeof(*q));return 0;
}
void kws_peak_reset(kws_peak*g){if(g){g->tick=0;memset(g->q,0,g->n*sizeof(*g->q));}}
int kws_peak_step(kws_peak*g,double ratio,const double*scores,uint8_t *eligible){
 if(!g||!scores||!eligible||!isfinite(ratio)||ratio<1||g->tick==UINT64_MAX)return -1;
 for(size_t i=0;i<g->n;i++)if(!isfinite(scores[i])||scores[i]<0)return -1;
 ++g->tick;
 for(size_t i=0;i<g->n;i++){
  kws_peak_query *q=&g->q[i];double v=scores[i];int rise=v>0&&v>=g->floor&&v>ratio*fmax(q->previous,1e-15);int ready=0;
  if(g->mode==KWS_PEAK_RISE)ready=rise;
  else{
   if(!q->pending&&rise){q->pending=1;q->start=g->tick;q->peak=v;}
   if(q->pending){
    q->peak=fmax(q->peak,v);uint64_t age=g->tick-q->start;
    if(age>g->wait)q->pending=0;
    ready=q->pending&&(g->mode==KWS_PEAK_RETRY||(age>0&&(v<=q->peak*g->drop||age>=g->wait)));
   }
  }
  eligible[i]=(uint8_t)ready;q->previous=v;
 }
 return 0;
}
int kws_peak_commit(kws_peak*g,int accepted,const uint8_t*eligible){
 if(!g||!eligible||(accepted!=0&&accepted!=1))return -1;
 for(size_t i=0;i<g->n;i++)if(eligible[i]>1)return -1;
 if(accepted)for(size_t i=0;i<g->n;i++)if(eligible[i])g->q[i].pending=0;
 return 0;
}
int kws_peak_budget_init(kws_peak_budget*b,uint64_t rate_num,uint64_t rate_den,uint64_t burst,uint64_t sample_rate){
 if(!b||!rate_num||!rate_den||!burst||!sample_rate||rate_den>UINT64_MAX/sample_rate)return -1;
 uint64_t unit=rate_den*sample_rate;
 if(burst>UINT64_MAX/unit)return -1;
 b->rate=rate_num;b->unit=unit;b->capacity=burst*unit;b->credit=b->capacity;b->clock=0;b->calls=0;return 0;
}
int kws_peak_budget_tick(kws_peak_budget*b,uint64_t stamp,int want,int*call){
 if(!b||!call||stamp<=b->clock||(want!=0&&want!=1)||!b->rate||!b->unit||b->credit>b->capacity||b->calls==UINT64_MAX)return -1;
 uint64_t dt=stamp-b->clock,space=b->capacity-b->credit;
 if(dt>space/b->rate)b->credit=b->capacity;
 else b->credit+=dt*b->rate;
 b->clock=stamp;*call=0;
 if(want&&b->credit>=b->unit){b->credit-=b->unit;++b->calls;*call=1;}
 return 0;
}
