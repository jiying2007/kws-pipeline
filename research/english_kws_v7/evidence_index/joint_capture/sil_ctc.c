#include "sil_ctc.h"
#include <math.h>
#include <stdint.h>
#define C 41
#define MAX_T 128
#define MAX_Q 64
#define ARMS 2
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

/* Four distinct collapsed strings, so sums are disjoint. SIL=40 is not blank. */
static int union_mass(const double *s,size_t t,const double *w,const uint16_t *q,size_t l,double *raw,double *weighted){
 double a=0,b=0;uint16_t v[MAX_Q];if(l>MAX_Q-2)return -1;
 for(unsigned mask=0;mask<4;mask++){
   size_t k=0;if(mask&1)v[k++]=40;
   for(size_t j=0;j<l;j++)v[k++]=q[j];
   if(mask&2)v[k++]=40;
   double lw=1;for(size_t j=0;j<k;j++)lw*=w[v[j]];
   double m=kw(s,t,w,v,k);
   if(!isfinite(m)||m<0||lw<=0)return -1;
   b+=m;a+=m/lw;
 }
 if(b>1.000001||!isfinite(a))return -1;
 *raw=a;*weighted=b;return 0;
}
int kws_sil_ctc_span(const float *p,size_t t,const double *w,const uint16_t *q,size_t l,double *raw,double *weighted,double *den){
 if(!p||!w||!q||!raw||!weighted||!den||!t||t>MAX_T||!l||l>MAX_Q-2||!valid_weights(w))return -1;
 for(size_t j=0;j<l;j++)if(!q[j]||q[j]>=40)return -1;
 double s[MAX_T*C],a,b;if(scale(p,t,w,s,den)||union_mass(s,t,w,q,l,&a,&b))return -1;
 *raw=a>0?log(a)+*den:FLOOR;*weighted=b>0?log(b)+*den:FLOOR;return 0;
}
int kws_sil_ctc_scan(const float *p,size_t frames,const double *w,const uint16_t *q,size_t stride,const uint16_t *lens,size_t nq,const uint16_t *widths,size_t nw,float *scores,uint16_t *best){
 if(!p||!w||!q||!lens||!widths||!scores||!best||!nq||!nw||!stride||frames>SIZE_MAX/C||nq>SIZE_MAX/stride||nq>SIZE_MAX/ARMS/(frames/4+1)||!valid_weights(w))return -1;
 for(size_t j=0;j<nq;j++){if(!lens[j]||lens[j]>stride||lens[j]>MAX_Q-2)return -1;for(size_t i=0;i<lens[j];i++)if(!q[j*stride+i]||q[j*stride+i]>=40)return -1;}
 for(size_t i=0;i<nw;i++)if(!widths[i]||widths[i]>MAX_T)return -1;
 double sc[MAX_T*C],logz;
 for(size_t t=3;t<frames;t+=4){
  size_t off=t/4*nq*ARMS;
  for(size_t j=0;j<nq*ARMS;j++){scores[off+j]=(float)FLOOR;best[off+j]=0;}
  for(size_t i=0;i<nw;i++){
   size_t win=widths[i];if(win>t+1)continue;
   if(scale(p+(t+1-win)*C,win,w,sc,&logz))return -1;
   for(size_t j=0;j<nq;j++){
    size_t L=lens[j];double a,b;if(union_mass(sc,win,w,q+j*stride,L,&a,&b))return -1;
    double v[2]={a>0?(log(a)+logz)/L:FLOOR,b>0?log(b)/L:FLOOR};
    for(size_t k=0;k<2;k++){size_t ix=off+j*2+k;if(v[k]>scores[ix]){scores[ix]=v[k];best[ix]=win;}}
   }
  }
 }
 return 0;
}
