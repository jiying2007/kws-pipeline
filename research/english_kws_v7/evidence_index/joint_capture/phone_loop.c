#include "phone_loop.h"
#include <math.h>
#include <stdint.h>
#define C 40
#define MAX_T 128
#define MAX_Q 64
#define FLOOR (-1000.0)
static int valid_params(const double *prior,const double *stay){
    double s=0;for(size_t j=0;j<C;j++){if(!isfinite(prior[j])||prior[j]<=0||!isfinite(stay[j])||stay[j]<=0||stay[j]>=1)return 0;s+=prior[j];}return fabs(s-1)<1e-8;
}
static int scale(const float *p,size_t t,const double *prior,const double *stay,double *scaled,double *den){
    double a[C],b[C],z=0;*den=0;
    for(size_t j=0;j<C;j++){if(!isfinite(p[j])||p[j]<0||p[j]>1.000001f)return -1;a[j]=prior[j]*p[j];z+=a[j];}
    if(!(z>0))return -1;
    *den=log(z);for(size_t j=0;j<C;j++){a[j]/=z;scaled[j]=p[j]/z;}
    for(size_t i=1;i<t;i++){
        double jump=0;for(size_t j=0;j<C;j++)jump+=a[j]*(1-stay[j]);z=0;
        for(size_t j=0;j<C;j++){float v=p[i*C+j];if(!isfinite(v)||v<0||v>1.000001f)return -1;b[j]=(a[j]*stay[j]+jump*prior[j])*v;z+=b[j];}
        if(!(z>0))return -1;
        *den+=log(z);for(size_t j=0;j<C;j++){a[j]=b[j]/z;scaled[i*C+j]=p[i*C+j]/z;}
    }
    return 0;
}
static double kw(const double *sc,size_t t,const double *prior,const double *stay,const uint16_t *q,size_t l,int cond){
    if(l>t)return 0;
    uint16_t state[MAX_Q+2];double a[MAX_Q+2]={0},ss[MAX_Q+2],tr[MAX_Q+2];
    state[0]=0;for(size_t i=0;i<l;i++)state[i+1]=q[i];state[l+1]=0;
    for(size_t i=0;i<l+2;i++){ss[i]=stay[state[i]];tr[i]=i?(1-stay[state[i-1]])*(cond?1:prior[state[i]]):0;}
    a[0]=prior[0]*sc[0];a[1]=(cond?1-prior[0]:prior[q[0]])*sc[q[0]];
    for(size_t i=1;i<t;i++){const double *v=sc+i*C;for(size_t j=l+1;j>0;j--)a[j]=(a[j]*ss[j]+a[j-1]*tr[j])*v[state[j]];a[0]*=ss[0]*v[0];}
    return a[l]+a[l+1];
}
int kws_loop_span_mode(const float *p,size_t t,const double *prior,const double *stay,const uint16_t *q,size_t l,double *num,double *den,int cond){
    if(!p||!prior||!stay||!q||!num||!den||t<1||t>MAX_T||l<1||l>MAX_Q||!valid_params(prior,stay))return -1;
    for(size_t i=0;i<l;i++)if(!q[i]||q[i]>=C)return -1;
    double sc[MAX_T*C];if(scale(p,t,prior,stay,sc,den))return -1;
    double v=kw(sc,t,prior,stay,q,l,cond);if((!cond&&v>1.000001)||!isfinite(v))return -1;*num=v>0?log(v)+*den:FLOOR;return 0;
}
int kws_loop_scan_mode(const float *p,size_t frames,const double *prior,const double *stay,const uint16_t *q,size_t stride,const uint16_t *lens,size_t nq,const uint16_t *widths,size_t nw,float *ratio,float *absolute,uint16_t *best,int cond){
    if(!p||!prior||!stay||!q||!lens||!widths||!ratio||!absolute||!best||!nq||!nw||!stride||frames>SIZE_MAX/C||nq>SIZE_MAX/stride||nq>SIZE_MAX/(frames/4+1)||!valid_params(prior,stay))return -1;
    for(size_t j=0;j<nq;j++){if(!lens[j]||lens[j]>stride||lens[j]>MAX_Q)return -1;for(size_t k=0;k<lens[j];k++)if(!q[j*stride+k]||q[j*stride+k]>=C)return -1;}
    for(size_t w=0;w<nw;w++)if(!widths[w]||widths[w]>MAX_T)return -1;
    double sc[MAX_T*C],den;
    for(size_t t=3;t<frames;t+=4){
        size_t off=(t/4)*nq;for(size_t j=0;j<nq;j++){ratio[off+j]=(float)FLOOR;absolute[off+j]=(float)FLOOR;best[off+j]=0;}
        for(size_t i=0;i<nw;i++){size_t w=widths[i];if(w>t+1)continue;if(scale(p+(t+1-w)*C,w,prior,stay,sc,&den))return -1;
            for(size_t j=0;j<nq;j++){double m=kw(sc,w,prior,stay,q+j*stride,lens[j],cond);if((!cond&&m>1.000001)||!isfinite(m))return -1;
                if(m>0){double rr=log(m)/lens[j],aa=(log(m)+den)/lens[j];if(rr>ratio[off+j]){ratio[off+j]=(float)rr;best[off+j]=(uint16_t)w;}if(aa>absolute[off+j])absolute[off+j]=(float)aa;}
            }
        }
    }
    return 0;
}

int kws_loop_span(const float *p,size_t t,const double *prior,const double *stay,const uint16_t *q,size_t l,double *num,double *den){return kws_loop_span_mode(p,t,prior,stay,q,l,num,den,0);}
int kws_loop_scan(const float *p,size_t frames,const double *prior,const double *stay,const uint16_t *q,size_t stride,const uint16_t *lens,size_t nq,const uint16_t *widths,size_t nw,float *ratio,float *absolute,uint16_t *best){return kws_loop_scan_mode(p,frames,prior,stay,q,stride,lens,nq,widths,nw,ratio,absolute,best,0);}
