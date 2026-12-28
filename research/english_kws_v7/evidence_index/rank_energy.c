#include "rank_energy.h"
#include <math.h>
#include <string.h>
#include <limits.h>
void kws_rank_energy_init(kws_rank_energy_state *s){if(s)memset(s,0,sizeof(*s));}
int kws_rank_energy_feed(kws_rank_energy_state *s,const int16_t *pcm,size_t n){
 if(!s||(!pcm&&n)||n>UINT64_MAX-s->samples)return -1;
 for(size_t i=0;i<n;i++){int64_t x=pcm[i];s->total+=(uint64_t)(x*x);s->samples++;if(s->samples%KWS_ENERGY_HOP==0)s->prefix[(s->samples/KWS_ENERGY_HOP)%KWS_ENERGY_RING]=s->total;}
 return 0;
}
static int energy(const kws_rank_energy_state *s,uint64_t a,uint64_t b,double *v){
 uint64_t now=s->samples/KWS_ENERGY_HOP,ia=a/KWS_ENERGY_HOP,ib=b/KWS_ENERGY_HOP;
 if(a>b||b>s->samples||a%KWS_ENERGY_HOP||b%KWS_ENERGY_HOP||now-ia>=KWS_ENERGY_RING)return -1;
 uint64_t e=s->prefix[ib%KWS_ENERGY_RING]-s->prefix[ia%KWS_ENERGY_RING];
 *v=log1p((double)e/(double)(b>a?b-a:1));return 0;
}
static uint64_t maxu(uint64_t a,uint64_t b){return a>b?a:b;}
int kws_rank_energy_scores(const kws_rank_energy_state *s,const double *d,size_t ages,const double duration[2],const double w[9],const double mean[9],const double sd[9],double *out){
 if(!s||!d||!out||!duration||!w||!mean||!sd||!ages||ages>35||s->samples<880||(s->samples-880)%640)return -1;
 for(int r=0;r<2;r++)if(!isfinite(duration[r])||duration[r]<=0)return -1;
 for(int k=0;k<9;k++)if(!isfinite(w[k])||!isfinite(mean[k])||!isfinite(sd[k])||sd[k]<=0)return -1;
 uint64_t end=s->samples,tick=(end-880)/640;
 for(size_t a=0;a<ages;a++){
  double d0=d[2*a],d1=d[2*a+1];
  if(isnan(d0)||isnan(d1)||d0==-INFINITY||d1==-INFINITY||isfinite(d0)!=isfinite(d1)||(isfinite(d0)&&a>tick))return -1;
  if(!isfinite(d0)){out[2*a]=INFINITY;out[2*a+1]=INFINITY;continue;}
  uint64_t st=(tick-a)*640;
  double before,on,tail,prev,whole;
  if(energy(s,st>=640?st-640:0,st,&before)||energy(s,st,st+640<end?st+640:end,&on)||energy(s,maxu(st,end>=640?end-640:0),end,&tail)||energy(s,maxu(st,end>=1280?end-1280:0),maxu(st,end>=640?end-640:0),&prev)||energy(s,st,end,&whole))return -1;
  for(int r=0;r<2;r++){
   double dur=log((double)(end-st)/duration[r]);double x[9]={-d[2*a+r],d[2*a+1-r]-d[2*a+r],-fabs(dur),dur,on-before,prev-tail,whole,on-whole,tail-whole};double score=0;
   for(int k=0;k<9;k++)score+=((x[k]-mean[k])/sd[k])*w[k];
   if(!isfinite(score))return -1;
   out[2*a+r]=-score;
  }
 }
 return 0;
}
