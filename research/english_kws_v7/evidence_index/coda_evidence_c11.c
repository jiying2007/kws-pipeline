#include "coda_evidence_c11.h"
#include <math.h>
#include <string.h>
int kws_coda_init(kws_coda_feature *s,unsigned clock){
 if(!s||(clock!=10&&clock!=40))return -1;
 memset(s,0,sizeof(*s));s->clock=clock;return 0;
}
int kws_coda_push(kws_coda_feature *s,const float *mel,double *out){
 if(!s||!mel||!out||(s->clock!=10&&s->clock!=40))return -1;
 for(size_t i=0;i<80;i++)if(!isfinite(mel[i]))return -1;
 for(size_t i=0;i<80;i++)s->accum[i]+=mel[i];
 unsigned m=s->clock==40?4u:1u;
 if(++s->pending<m)return 0;
 double row[80];for(size_t i=0;i<80;i++){row[i]=s->accum[i]/m;s->accum[i]=0;}
 s->pending=0;
 if(s->count==0)for(size_t j=0;j<7;j++)memcpy(s->history[j],row,sizeof(row));
 else{memmove(s->history[0],s->history[1],6u*80u*sizeof(double));memcpy(s->history[6],row,sizeof(row));}
 if(s->count<7)s->count++;
 unsigned sn=s->clock==10?3u:1u,ln=s->clock==10?7u:2u;
 for(size_t i=0;i<80;i++){
  double a=0,b=0;for(unsigned j=7-sn;j<7;j++)a+=s->history[j][i];for(unsigned j=7-ln;j<7;j++)b+=s->history[j][i];
  a/=sn;b/=ln;out[i]=row[i];out[i+80]=a;out[i+160]=b;out[i+240]=row[i]-a;
 }
 return 1;
}
int kws_coda_logit(const double*x,const float*mu,const float*sd,const float*w,float b,double*out){
 if(!x||!mu||!sd||!w||!out||!isfinite(b))return -1;
 double y=b;
 for(size_t i=0;i<320;i++){
  if(!isfinite(x[i])||!isfinite(mu[i])||!isfinite(sd[i])||sd[i]<=0||!isfinite(w[i]))return -1;
  double z=(x[i]-mu[i])/sd[i];if(z>8)z=8;if(z<-8)z=-8;y+=z*w[i];
 }
 if(!isfinite(y))return -1;
 *out=y;return 0;
}
int kws_coda_gate(const uint64_t*t,const double*v,size_t n,uint64_t event,uint64_t lookback,uint64_t delay,int present,double*score,uint64_t*emission){
 if(!t||!v||!score||!emission||!n||delay>UINT64_MAX-event||(present!=0&&present!=1))return -1;
 uint64_t end=event+delay,begin=event>lookback?event-lookback:0;
 for(size_t i=0;i<n;i++)if(!isfinite(v[i])||(i&&t[i]<=t[i-1]))return -1;
 if(end>t[n-1])return 0;
 size_t k=0;double max=-INFINITY;
 for(size_t i=0;i<n;i++)if(t[i]>=begin&&t[i]<=end){if(2*v[i]>max)max=2*v[i];k++;}
 if(!k)return 0;
 double sum=0;for(size_t i=0;i<n;i++)if(t[i]>=begin&&t[i]<=end)sum+=exp(2*v[i]-max);
 *score=(max+log(sum)-log((double)k))/2;*emission=end;
 return (present?*score>0:*score<0)?1:2;
}
