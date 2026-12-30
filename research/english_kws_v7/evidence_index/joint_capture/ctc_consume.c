#include "ctc_consume.h"
#include <math.h>
#include <string.h>
#define QMAX 32
#define CMAX (QMAX+2)
#define GMAX 128
size_t kws_consume_scratch_bytes(size_t M,size_t G){
    if(!M||M>QMAX||G>GMAX)return 0;
    return 2*(CMAX+(M-1)*2*(G+1))*sizeof(double);
}
#define POS(a,k,r,g) ((a)[CMAX+((k-1)*2+(r))*(G+1)+(g)])
int kws_consume_mass(const float *p,size_t T,size_t C,uint16_t blank,
    const uint16_t *q,size_t M,size_t last,size_t G,int mode,const float *prior_raw,void *scratch,size_t bytes,double *out){
    if(!p||!q||!out||!T||C<2||C>512||blank>=C||!M||M>QMAX||!last||last>T||G>GMAX||(mode!=0&&mode!=1)||T>SIZE_MAX/(C*sizeof(float))) return -1;
    uint16_t map[512], seq[QMAX], uniq[QMAX]; size_t U=0;
    for(size_t i=0;i<M;i++){
        if(q[i]>=C||q[i]==blank)return -1;
        size_t j=0;while(j<U&&uniq[j]!=q[i])j++;
        if(j==U)uniq[U++]=q[i];
        seq[i]=(uint16_t)(j+1);
    }
    size_t N=U+2;
    for(size_t i=0;i<C;i++)map[i]=(uint16_t)(N-1);
    map[blank]=0;for(size_t i=0;i<U;i++)map[uniq[i]]=(uint16_t)(i+1);
    uint8_t next[QMAX][CMAX],hit[QMAX][CMAX];
    for(size_t k=0;k<M;k++)for(size_t c=1;c<N;c++){
        uint16_t a[QMAX];memcpy(a,seq,k*sizeof(*a));a[k]=(uint16_t)c;
        hit[k][c]=(uint8_t)(k+1==M&&!memcmp(a,seq,M*sizeof(*a)));
        size_t n=k+1<M?k+1:M-1;
        while(n&&memcmp(a+k+1-n,seq,n*sizeof(*a)))n--;
        next[k][c]=(uint8_t)n;
    }
    size_t need=kws_consume_scratch_bytes(M,G),stride=need/(2*sizeof(double));
    if(!scratch||bytes<need||((uintptr_t)scratch)%_Alignof(double))return -1;
    double *ss=scratch;memset(ss,0,need);
    /* Consumed physical prefix has zero lexical state, but its final
       previous-raw distribution remains; CTC repeat must not be invented. */
    if(prior_raw){
        double sum=0;
        for(size_t j=0;j<C;j++){float z=prior_raw[j];if(!isfinite(z)||z<0)return -1;ss[map[j]]+=z;sum+=z;}
        if(!isfinite(sum)||sum<=0)return -1;
        for(size_t c=0;c<N;c++)ss[c]/=sum;
    }else ss[0]=1.;
    double accepted=0.;size_t cur=0;
    for(size_t t=0;t<T;t++){
        double v[CMAX]={0},sum=0.;
        for(size_t j=0;j<C;j++){float z=p[t*C+j];if(!isfinite(z)||z<0)return -1;v[map[j]]+=z;sum+=z;}
        if(!isfinite(sum)||sum<=0)return -1;
        for(size_t c=0;c<N;c++)v[c]/=sum;
        double *a=ss+cur*stride,*b=ss+(cur^1)*stride;memset(b,0,stride*sizeof(double));
        double z=0;for(size_t c=0;c<N;c++)z+=a[c];
        b[0]+=z*v[0];
        for(size_t c=1;c<N;c++){
            b[c]+=a[c]*v[c];
            double w=(z-a[c])*v[c];if(w<0)w=0;
            if(hit[0][c]&&t>=T-last)accepted+=w;
            else if(next[0][c])POS(b,next[0][c],1,0)+=w;
            else b[c]+=w;
        }
        for(size_t k=1;k<M;k++){
            size_t r=seq[k-1];double bl=0,nb=0;
            for(size_t g=0;g<=G;g++){
                double x=POS(a,k,0,g),y=POS(a,k,1,g);bl+=x;nb+=y;
                double w=(x+y)*v[0];
                if(g<G)POS(b,k,0,g+1)+=w;else b[0]+=w;
                w=y*v[r];
                if(mode==0)POS(b,k,1,0)+=w;
                else if(g<G)POS(b,k,1,g+1)+=w;else b[r]+=w;
            }
            for(size_t c=1;c<N;c++){
                double w=(bl+(c==r?0:nb))*v[c];
                if(hit[k][c]&&t>=T-last)accepted+=w;
                else if(next[k][c])POS(b,next[k][c],1,0)+=w;
                else b[c]+=w;
            }
        }
        cur^=1;
    }
    double rem=0;double *a=ss+cur*stride;
    for(size_t c=0;c<N;c++)rem+=a[c];
    for(size_t k=1;k<M;k++)for(size_t g=0;g<=G;g++)rem+=POS(a,k,0,g)+POS(a,k,1,g);
    if(!isfinite(accepted)||fabs(accepted+rem-1)>1e-8)return -1;
    *out=accepted<0?0:accepted>1?1:accepted;return 0;
}
