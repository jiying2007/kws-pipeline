#include <stddef.h>
#include <stdint.h>
#include <math.h>
#define MQ 100
/* Exact CTC path mass over one posterior subspan, arbitrary native blank and valid token 0.
   Distinct variants are evaluated individually; max is not a union probability. */
static double mass(const float *p,size_t c,size_t t,const uint16_t *q,size_t l,size_t blank){
 double a[2*MQ+1]={0};a[0]=1.;double scale=0.;size_t n=2*l+1;
 for(size_t i=0;i<t;i++){
  const float *v=p+i*c;double z=0.;
  for(size_t j=n-1;j>0;j--){
   if(j&1){size_t k=(j-1)/2;double v0=a[j]+a[j-1];if(k&&q[k]!=q[k-1])v0+=a[j-2];a[j]=v0*v[q[k]];}
   else a[j]=(a[j]+a[j-1])*v[blank];
   z+=a[j];
  }
  a[0]*=v[blank];z+=a[0];if(!(z>0))return -1000.;
  scale+=log(z);for(size_t j=0;j<n;j++)a[j]/=z;
 }
 double a0=a[n-1]+a[n-2];return a0>0?scale+log(a0):-1000.;
}
/* posterior frame centers expressed in physical input coordinates. Native models have different
   center offsets. Only subspans fully inside the received prefix are considered. */
int kws_visible_scan(const float *p,size_t t,size_t c,size_t blank,const uint16_t *q,size_t stride,const uint16_t *lens,const uint16_t *group,const uint16_t *norm,size_t nv,size_t nq,int center,int samples,const int *widths,size_t nw,const int *lags,size_t nl,double *out,int *best){
 if(!p||!q||!lens||!group||!norm||!widths||!lags||!out||!best||!t||!c||blank>=c||!nq||!nv||!stride||samples<=0||center<0)return -1;
 for(size_t k=0;k<nv;k++){if(!lens[k]||lens[k]>MQ||lens[k]>stride||group[k]>=nq||!norm[k])return -1;for(size_t i=0;i<lens[k];i++)if(q[k*stride+i]>=c||q[k*stride+i]==blank)return -1;}
 for(size_t i=0;i<t*c;i++)if(!isfinite(p[i])||p[i]<0||p[i]>1.000001)return -1;
 for(size_t j=0;j<nq;j++){out[j]=-1000;best[j]=-1;}
 for(size_t a=0;a<nl;a++)for(size_t b=0;b<nw;b++){
  int end=samples-lags[a],start=end-widths[b];if(start<0||end>samples||end<=start)continue;
  size_t lo=0,hi=0;while(lo<t&&center+(int)lo*320<start)lo++;hi=lo;while(hi<t&&center+(int)hi*320<end)hi++;if(hi<=lo)continue;
  for(size_t k=0;k<nv;k++){size_t l=lens[k],need=l;const uint16_t *qq=q+k*stride;for(size_t j=1;j<l;j++)need+=(qq[j]==qq[j-1]);if(hi-lo<need)continue;
   double v=mass(p+lo*c,c,hi-lo,qq,l,blank)/norm[k];size_t g=group[k];if(v>out[g]){out[g]=v;best[g]=(int)(a*nw+b);}
  }
 }
 return 0;
}
