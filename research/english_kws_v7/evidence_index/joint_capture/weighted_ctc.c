#include "weighted_ctc.h"
#include <math.h>
#include <stdint.h>
#define C 40
#define MAX_T 128
#define MAX_Q 64
#define ARMS 4
#define FLOOR (-1000.0)
static int valid_weights(const double *w){for(size_t j=1;j<C;j++)if(!isfinite(w[j])||w[j]<=0||w[j]>1)return 0;return 1;}
/* Raw previous symbol state. Blank merges all paths. For a unigram LM no collapsed history
   besides raw previous symbol is required; a repeated phone after blank is a new token. */
static int scale(const float *p,size_t t,const double *w,double *scaled,double *logz){
 double a[C]={0},b[C],z=0;a[0]=1;*logz=0;
 for(size_t i=0;i<t;i++){
   double total=0;for(size_t j=0;j<C;j++)total+=a[j];
   z=0;for(size_t j=0;j<C;j++){float v=p[i*C+j];if(!isfinite(v)||v<0||v>1.000001f)return -1;
     double pred=j?(a[j]+(total-a[j])*w[j]):total;b[j]=pred*v;z+=b[j];}
   if(!(z>0))return -1;
   *logz+=log(z);for(size_t j=0;j<C;j++){a[j]=b[j]/z;scaled[i*C+j]=p[i*C+j]/z;}
 }
 return 0;
}
/* Weighted numerator paths scaled by denominator Z at each frame.
   Entering a nonblank from preceding blank or distinct phone gets w once; repeat self no weight. */
static double kw(const double *s,size_t t,const double *w,const uint16_t *q,size_t l){
 if(l>t)return 0;
 double a[2*MAX_Q+1]={0};a[0]=1;
 size_t n=2*l+1;
 for(size_t i=0;i<t;i++){
  const double *v=s+i*C;
  for(size_t j=n-1;j>0;j--){
   if(j&1){size_t k=(j-1)/2;uint16_t ph=q[k];double f=a[j-1];if(k&&q[k]!=q[k-1])f+=a[j-2];a[j]=(a[j]+w[ph]*f)*v[ph];}
   else a[j]=(a[j]+a[j-1])*v[0];
  }
  a[0]*=v[0];
 }
 return a[n-1]+a[n-2];
}
int kws_ctc_lm_span(const float *p,size_t t,const double *w,const uint16_t *q,size_t l,double *raw,double *weighted,double *den){
 if(!p||!w||!q||!raw||!weighted||!den||!t||t>MAX_T||!l||l>MAX_Q||!valid_weights(w))return -1;
 double lw=0;for(size_t j=0;j<l;j++){if(!q[j]||q[j]>=C)return -1;lw+=log(w[q[j]]);}
 double s[MAX_T*C];if(scale(p,t,w,s,den))return -1;
 double m=kw(s,t,w,q,l);if(m>1.000001||!isfinite(m))return -1;
 *weighted=m>0?log(m)+*den:FLOOR;*raw=m>0?*weighted-lw:FLOOR;
 return 0;
}
int kws_ctc_lm_scan(const float *p,size_t frames,const double *w,const uint16_t *q,size_t stride,const uint16_t *lens,size_t nq,const uint16_t *widths,size_t nw,const float *speech,float *scores,uint16_t *best){
 if(!p||!w||!q||!lens||!widths||!speech||!scores||!best||!nq||!nw||!stride||frames>SIZE_MAX/C||nq>SIZE_MAX/stride||nq>SIZE_MAX/ARMS/(frames/4+1)||nw>SIZE_MAX/(frames/4+1)||!valid_weights(w))return -1;
 for(size_t j=0;j<nq;j++){if(!lens[j]||lens[j]>stride||lens[j]>MAX_Q)return -1;for(size_t i=0;i<lens[j];i++)if(!q[j*stride+i]||q[j*stride+i]>=C)return -1;}
 for(size_t i=0;i<nw;i++)if(!widths[i]||widths[i]>MAX_T)return -1;
 double sc[MAX_T*C],logz;
 for(size_t t=3;t<frames;t+=4){
  size_t tick=t/4,off=tick*nq*ARMS;
  for(size_t j=0;j<nq*ARMS;j++){scores[off+j]=(float)FLOOR;best[off+j]=0;}
  for(size_t i=0;i<nw;i++){
   size_t win=widths[i];if(win>t+1)continue;
   double g=speech[tick*nw+i];if(!isfinite(g)||g>0)return -1;
   if(scale(p+(t+1-win)*C,win,w,sc,&logz))return -1;
   for(size_t j=0;j<nq;j++){
    const uint16_t *qq=q+j*stride;size_t L=lens[j];double m=kw(sc,win,w,qq,L);if(m>1.000001||!isfinite(m))return -1;
    if(!(m>0))continue;
    double lw=0;for(size_t k=0;k<L;k++)lw+=log(w[qq[k]]);
    double r=log(m),raw=r+logz-lw,v[ARMS]={raw/L,r/L,(r-lw)/L,(r+g)/L};
    for(size_t a=0;a<ARMS;a++){size_t k=off+j*ARMS+a;if(v[a]>scores[k]){scores[k]=(float)v[a];best[k]=(uint16_t)win;}}
   }
  }
 }
 return 0;
}
