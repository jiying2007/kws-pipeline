#include "conditional_state_locator_c11.h"
#include <math.h>
#include <stdint.h>
static int shape(size_t f,size_t c,size_t q){
 return f>0&&f<=512&&c>1&&c<=256&&q>0&&q<=32;
}
static unsigned label(const unsigned *ph,size_t s){return s%2?0:ph[s/2];}
static int skip(const unsigned *ph,size_t s){return s>=2 && !(s%2) && label(ph,s)!=label(ph,s-2);}
static double la(double a,double b){if(a==-INFINITY)return b;if(b==-INFINITY)return a;double m=fmax(a,b);return m+log1p(exp(-fabs(a-b)));}
int kws_csl_prepare(const float *w,const float *mu,const float *sd,size_t f,size_t c,const unsigned *ph,size_t q,double *dst,size_t n){
 if(!w||!mu||!sd||!ph||!dst||!shape(f,c,q)||n<(2*q-1)*(f+1))return -1;
 for(size_t i=0;i<q;i++)if(ph[i]==0||ph[i]>=c)return -1;
 for(size_t i=0;i<f;i++)if(!isfinite(mu[i])||!isfinite(sd[i])||sd[i]<=0)return -1;
 size_t s=2*q-1,d=3*(c+1);
 for(size_t j=0;j<s;j++){
  size_t i=j/2,k=label(ph,j),l=j%2?ph[i]:i?ph[i-1]:c,r=i+1<q?ph[i+1]:c;
  double b=w[f*d+k]+.5*((double)w[f*d+c+1+l]+w[f*d+2*(c+1)+r]);
  for(size_t a=0;a<f;a++){
   double v=(w[a*d+k]+.5*((double)w[a*d+c+1+l]+w[a*d+2*(c+1)+r]))/sd[a];
   if(!isfinite(v))return -1;
   dst[j*(f+1)+a]=v;b-=v*mu[a];
  }
  if(!isfinite(b))return -1;
  dst[j*(f+1)+f]=b;
 }
 return 0;
}
int kws_csl_energies(const double *lp,const double *x,size_t t,size_t f,size_t c,const unsigned *ph,size_t q,const double *proj,double *scores,size_t n){
 if(!lp||!x||!ph||!proj||!scores||!shape(f,c,q)||t==0||t>75||n<t*(2*q-1))return -1;
 for(size_t i=0;i<q;i++)if(ph[i]==0||ph[i]>=c)return -1;
 size_t s=2*q-1;
 for(size_t a=0;a<t;a++)for(size_t j=0;j<s;j++){
  const double *ww=proj+j*(f+1);double v=lp[a*c+label(ph,j)]+ww[f];
  for(size_t k=0;k<f;k++)v+=x[a*f+k]*ww[k];
  if(!isfinite(v))return -1;
  scores[a*s+j]=v;
 }
 return 0;
}
int kws_csl_state(const double *e,size_t t,const unsigned *ph,size_t q,size_t pos,double *work,size_t n,double *occ,double *mass){
 if(!e||!ph||!work||!occ||!mass||q==0||q>32||t==0||t>75||pos>=q)return -1;
 size_t s=2*q-1,need=q;for(size_t i=0;i<q;i++){if(!ph[i])return -1;if(i&&ph[i]==ph[i-1])need++;}
 if(t<need||n<t*s+2*s)return -1;
 for(size_t i=0;i<t*s;i++)if(!isfinite(e[i]))return -1;
 double *a=work,*next=work+t*s,*cur=next+s;for(size_t j=0;j<s;j++)a[j]=-INFINITY;
 a[0]=e[0];
 for(size_t i=1;i<t;i++)for(size_t j=0;j<s;j++){
  const double *v=a+(i-1)*s;double z=v[j];if(j)z=la(z,v[j-1]);if(skip(ph,j))z=la(z,v[j-2]);a[i*s+j]=e[i*s+j]+z;
 }
 *mass=a[(t-1)*s+s-1];if(!isfinite(*mass))return -1;
 for(size_t j=0;j<s;j++)next[j]=-INFINITY;
 next[s-1]=0;size_t k=2*pos;occ[t-1]=exp(a[(t-1)*s+k]+next[k]-*mass);
 for(size_t i=t-1;i-->0;){
  for(size_t j=0;j<s;j++){
   double z=next[j]+e[(i+1)*s+j];if(j+1<s)z=la(z,next[j+1]+e[(i+1)*s+j+1]);if(j+2<s&&skip(ph,j+2))z=la(z,next[j+2]+e[(i+1)*s+j+2]);cur[j]=z;
  }
  occ[i]=exp(a[i*s+k]+cur[k]-*mass);double *tmp=next;next=cur;cur=tmp;
 }
 return 0;
}
