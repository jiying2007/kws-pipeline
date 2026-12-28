#include "aligned_event_evidence_c11.h"
#include <math.h>
int kws_aev_reduce(const double *lp,const double *x,size_t t,size_t f,size_t c,const unsigned *ph,size_t q,const double *occ,
 const double *mu,const double *sd,const double *w,const double *b,const uint8_t *present,double *out,double *scratch,size_t cap){
 if(!lp||!x||!ph||!occ||!mu||!sd||!w||!b||!present||!out||!scratch||t==0||t>75||q==0||q>32||f==0||f>512||c<3||c>256||cap<6*q+f+2*c)return -1;
 double *st=scratch,*pool=st+6*q,*p=pool+f,*z=p+c;size_t valid=0;
 for(size_t k=0;k<c;k++)valid+=present[k]!=0;
 if(valid<2)return -1;
 for(size_t k=0;k<f;k++)if(!isfinite(mu[k])||!isfinite(sd[k])||sd[k]<=0)return -1;
 for(size_t j=0;j<q;j++){
  unsigned y=ph[j];if(!y||y>=c)return -1;double sum=0,center=0,second=0;
  for(size_t k=0;k<f;k++)pool[k]=0;
  for(size_t k=0;k<c;k++)p[k]=0;
  for(size_t i=0;i<t;i++){
   double u=occ[j*t+i];if(!isfinite(u)||u<0)return -1;sum+=u;center+=u*i;second+=u*i*i;
   for(size_t k=0;k<c;k++)p[k]+=u*lp[i*c+k];
   for(size_t k=0;k<f;k++)pool[k]+=u*x[i*f+k];
  }
  if(!(sum>0)||!isfinite(sum))return -1;
  for(size_t k=0;k<c;k++)p[k]/=sum;
  for(size_t k=0;k<f;k++)pool[k]=(pool[k]/sum-mu[k])/sd[k];
  double other=-INFINITY,comp=-INFINITY;
  for(size_t k=0;k<c;k++){
   double v=b[k];for(size_t i=0;i<f;i++)v+=pool[i]*w[i*c+k];z[k]=v;
   if(k!=y&&k!=0)other=fmax(other,p[k]);
   if(k!=y&&present[k])comp=fmax(comp,v);
  }
  center/=sum;second/=sum;double *u=st+6*j;
  u[0]=p[y];u[1]=p[y]-other;u[2]=present[y]?z[y]:0;u[3]=present[y]?z[y]-comp:0;
  u[4]=log1p(sqrt(fmax(0,second-center*center)));u[5]=present[y]?1:0;
  for(size_t k=0;k<6;k++)if(!isfinite(u[k]))return -1;
 }
 for(size_t k=0;k<6;k++){
  double a[32],mean=0,min=INFINITY,ss=0;
  for(size_t j=0;j<q;j++){a[j]=st[6*j+k];mean+=a[j];min=fmin(min,a[j]);}
  mean/=q;
  for(size_t j=0;j<q;j++){double d=a[j]-mean;ss+=d*d;for(size_t i=j;i>0&&a[i]<a[i-1];i--){double v=a[i];a[i]=a[i-1];a[i-1]=v;}}
  /* variance must use original values (insertion sorting mutates a). */
  ss=0;for(size_t j=0;j<q;j++){double d=st[6*j+k]-mean;ss+=d*d;}
  out[k]=mean;out[6+k]=min;out[12+k]=st[6*(q-1)+k];out[18+k]=a[q/4];out[24+k]=sqrt(ss/q);
 }
 return 0;
}
int kws_aev_logit(const double *features,size_t dim,const unsigned *cols,size_t n,const double *mu,const double *sd,const double *hw,const double *hb,size_t hidden,const double *ow,double ob,double *out){
 if(!features||!cols||!mu||!sd||!hw||!hb||!ow||!out||dim==0||dim>63||n==0||n>63||hidden==0||hidden>16||!isfinite(ob))return -1;
 double a[63];for(size_t i=0;i<n;i++){if(cols[i]>=dim||!isfinite(features[cols[i]])||!isfinite(mu[i])||!isfinite(sd[i])||sd[i]<=0)return -1;a[i]=(features[cols[i]]-mu[i])/sd[i];}
 double v=ob;for(size_t j=0;j<hidden;j++){double h=hb[j];for(size_t i=0;i<n;i++)h+=a[i]*hw[i*hidden+j];v+=tanh(h)*ow[j];}
 if(!isfinite(v))return -1;
 *out=v;return 0;
}
