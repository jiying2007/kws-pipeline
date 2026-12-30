#include "owned_completion.h"
#include <stdint.h>
#include <stddef.h>
#include <string.h>
#include <math.h>
#define MMAX 32
#define CMAX 35
#define RMAX 256
typedef struct {
 size_t m,c,raw;
 uint16_t map[RMAX];
 uint8_t dest[MMAX][CMAX],hit[MMAX][CMAX];
 double state[MMAX][CMAX];
} kws_owned;
size_t kws_owned_bytes(void){return sizeof(kws_owned);}
int kws_owned_init(void *ptr,size_t raw,size_t blank,const uint16_t *q,size_t m){
 if(!ptr||!q||raw<2||raw>RMAX||blank>=raw||!m||m>MMAX)return -1;
 kws_owned *s=ptr;memset(s,0,sizeof(*s));s->raw=raw;s->m=m;uint16_t uniq[MMAX],seq[MMAX];size_t n=0;
 for(size_t i=0;i<m;i++){
  if(q[i]>=raw||q[i]==blank)return -1;
  size_t k=0;while(k<n&&uniq[k]!=q[i])k++;if(k==n)uniq[n++]=q[i];seq[i]=(uint16_t)(k+1);
 }
 s->c=n+2;for(size_t j=0;j<raw;j++)s->map[j]=(uint16_t)(s->c-1);s->map[blank]=0;for(size_t i=0;i<n;i++)s->map[uniq[i]]=(uint16_t)(i+1);
 for(size_t st=0;st<m;st++)for(size_t c=1;c<s->c;c++){
  uint16_t tmp[MMAX];for(size_t j=0;j<st;j++)tmp[j]=seq[j];tmp[st]=(uint16_t)c;
  s->hit[st][c]=(uint8_t)(st+1==m&&!memcmp(tmp,seq,m*sizeof(uint16_t)));
  size_t k=st+1<m?st+1:m-1;while(k&&memcmp(tmp+st+1-k,seq,k*sizeof(uint16_t)))k--;
  s->dest[st][c]=(uint8_t)k;
 }
 s->state[0][0]=1.;return 0;
}
static double step(const kws_owned *s,double a[MMAX][CMAX],double b[MMAX][CMAX],const double *p,int absorb){
 memset(b,0,sizeof(double)*MMAX*CMAX);double accepted=0.;
 for(size_t st=0;st<s->m;st++){
  double v=0;for(size_t k=0;k<s->c;k++)v+=a[st][k];
  b[st][0]+=v*p[0];
  for(size_t k=1;k<s->c;k++){
   b[st][k]+=a[st][k]*p[k];
   double w=fmax(0.,v-a[st][k])*p[k];
   if(absorb&&s->hit[st][k])accepted+=w;else b[s->dest[st][k]][k]+=w;
  }
 }
 return accepted;
}
/* Caller supplies a single physically owned new frame block, never overlapping old frames.
   Unconditional state persists; survival state resets exactly once per interval and absorbs
   the first completion within that interval. Earlier matches may fall back and later repeat. */
int kws_owned_update(void *ptr,const float *p,size_t frames,double *out){
 if(!ptr||!p||!out||!frames)return -1;
 kws_owned *s=ptr;if(!s->m||s->m>MMAX||s->raw<2||s->raw>RMAX||frames>SIZE_MAX/s->raw||s->c<2||s->c>CMAX)return -1;
 /* Validate before mutating state, including normalized row support. */
 for(size_t i=0;i<frames;i++){
  double z=0;for(size_t j=0;j<s->raw;j++){float v=p[i*s->raw+j];if(!isfinite(v)||v<0)return -1;z+=v;}if(!(z>0))return -1;
 }
 double d[2][MMAX][CMAX],surv[2][MMAX][CMAX];memcpy(d[0],s->state,sizeof(s->state));memcpy(surv[0],s->state,sizeof(s->state));size_t cur=0;double accepted=0;
 for(size_t i=0;i<frames;i++){
  double prob[CMAX]={0},z=0;for(size_t j=0;j<s->raw;j++){double v=p[i*s->raw+j];prob[s->map[j]]+=v;z+=v;}for(size_t k=0;k<s->c;k++)prob[k]/=z;
  size_t nxt=cur^1;step(s,d[cur],d[nxt],prob,0);accepted+=step(s,surv[cur],surv[nxt],prob,1);cur=nxt;
 }
 double total=0,remaining=0;for(size_t st=0;st<s->m;st++)for(size_t k=0;k<s->c;k++){total+=d[cur][st][k];remaining+=surv[cur][st][k];}
 if(!isfinite(accepted)||fabs(total-1)>1e-8||fabs(remaining+accepted-1)>1e-8)return -1;
 memcpy(s->state,d[cur],sizeof(s->state));*out=fmin(1.,fmax(0.,accepted));return 0;
}
