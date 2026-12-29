#include "ctc_recent_prepared.h"
#include <math.h>
#include <stdint.h>
/* Exact full collapsed transcript from prepared per-row exp weights.
   Returns log probability; no wildcard, no annotation or padding assumption. */
int kws_ctc_exact_prepared(const double *x,size_t T,size_t raw,const uint16_t *q,size_t M,double *out) {
 if(!x||!q||!out||!T||!M||M>KWS_RECENT_MAX_QUERY||raw<2||raw>KWS_RECENT_MAX_RAW||T>SIZE_MAX/(raw+1))return -1;
 size_t S=2*M+1;uint16_t z[2*KWS_RECENT_MAX_QUERY+1]={0};
 for(size_t i=0;i<M;i++){if(!q[i]||q[i]>=raw)return -1;z[2*i+1]=q[i];}
 double a[2][2*KWS_RECENT_MAX_QUERY+1]={{0}},scale=0.;a[0][0]=1.;size_t cur=0;
 for(size_t t=0;t<T;t++){
  const double *row=x+t*(raw+1);double norm=row[raw],sum=0.;if(!isfinite(norm)||norm<=0.)return -1;size_t nxt=cur^1;
  for(size_t i=0;i<S;i++){
   double v=a[cur][i];if(i)v+=a[cur][i-1];if(i>=2&&z[i]&&z[i]!=z[i-2])v+=a[cur][i-2];
   double w=row[z[i]];if(!isfinite(w)||w<0.)return -1;a[nxt][i]=v*w/norm;sum+=a[nxt][i];
  }
  if(sum==0.){*out=-INFINITY;return 0;}
  if(!isfinite(sum)||sum<0.)return -1;
  for(size_t i=0;i<S;i++)a[nxt][i]/=sum;
  scale+=log(sum);cur=nxt;
 }
 double v=a[cur][S-1]+a[cur][S-2];*out=v>0.?scale+log(v):-INFINITY;return 0;
}
