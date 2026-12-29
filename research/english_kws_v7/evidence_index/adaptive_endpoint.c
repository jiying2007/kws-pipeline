#include "adaptive_endpoint.h"
#include <math.h>
#include <string.h>
#define BLOCK 320u
static uint32_t lower(const double *a,uint32_t n,double v){
 uint32_t lo=0,hi=n;while(lo<hi){uint32_t m=lo+(hi-lo)/2;if(a[m]<v)lo=m+1;else hi=m;}return lo;
}
static void add(kws_adaptive_endpoint *s,double x){
 uint32_t n=s->n;
 if(n==100){uint32_t k=lower(s->sorted,n,s->ring[s->next]);memmove(s->sorted+k,s->sorted+k+1,(n-k-1)*sizeof(double));--n;}
 uint32_t p=lower(s->sorted,n,x);
 memmove(s->sorted+p+1,s->sorted+p,(n-p)*sizeof(double));s->sorted[p]=x;s->ring[s->next]=x;s->next=(s->next+1)%100;s->n=n+1;
}
int kws_adaptive_init(kws_adaptive_endpoint *s,uint32_t hang){
 if(!s||!hang||hang>180)return -1;
 memset(s,0,sizeof(*s));s->hang=hang;return 0;
}
int kws_adaptive_step(kws_adaptive_endpoint *s,double x,kws_endpoint_segment *r){
 if(!s||!r||!isfinite(x)||s->clock>UINT64_MAX-BLOCK)return -1;
 s->clock+=BLOCK;
 if(s->n<25){add(s,x);return 0;}
 double floor=s->sorted[(s->n-1)/5], hi=fmax(-75.,floor+9.),lo=fmax(-81.,floor+4.);
 if(!s->active){
  s->high_run=x>=hi?s->high_run+1:0;
  if(s->high_run>=2){
   s->onset=s->clock-2*BLOCK;
   s->start=s->onset>6*BLOCK?s->onset-6*BLOCK:0;
   s->low_run=0;s->active=1;
  }
  if(x<hi)add(s,x);
  return 0;
 }
 s->low_run=x<lo?s->low_run+1:0;
 int longp=s->clock-s->onset>=180*BLOCK;
 if(s->low_run>=s->hang||longp){
  r->start=s->start;r->cut=s->clock;r->last=s->clock-s->low_run*BLOCK;r->reason=longp?2:1;
  uint64_t spoken=r->last-s->onset;
  s->active=0;s->high_run=s->low_run=0;
  return spoken>=6*BLOCK?1:0;
 }
 return 0;
}
