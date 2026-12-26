#include "ordered_segment_emit_c11.h"
#include <math.h>
#include <stdint.h>
void kws_ordered_emit_reset(kws_ordered_emit *s){if(s){s->tick=0;s->eligible_start=0;}}
int kws_ordered_emit_tick(kws_ordered_emit *s,const float *a,const float *b,size_t w,float bias,size_t *start,size_t *end,size_t *role,float *score){
 if(!s||!a||!b||!w||!start||!end||!role||!score||!isfinite(bias)||s->tick==SIZE_MAX||s->eligible_start>s->tick)return -1;
 size_t n=0;for(size_t j=0;j<w;j++){if(isnan(a[j])||isnan(b[j])||a[j]==INFINITY||b[j]==INFINITY)return -1;n+=(size_t)isfinite(a[j])+(size_t)isfinite(b[j]);}
 const float prior=logf((float)(n?n:1));size_t limit=s->tick-s->eligible_start+1;if(limit>w)limit=w;
 float best=-INFINITY;size_t age=0,r=0;
 for(size_t j=0;j<limit;j++){float v=4*a[j]+bias-prior;if(v>best){best=v;age=j;r=0;}v=4*b[j]+bias-prior;if(v>best){best=v;age=j;r=1;}}
 *score=best;
 if(best>0){*start=s->tick-age;*end=s->tick;*role=r;s->eligible_start=s->tick+1;s->tick++;return 1;}
 s->tick++;return 0;
}
