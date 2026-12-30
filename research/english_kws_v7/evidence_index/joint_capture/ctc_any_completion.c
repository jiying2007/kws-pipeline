#include "ctc_any_completion.h"
#include <math.h>
#include <string.h>
#define MAX_C 512
#define MAX_M 32
#define MAX_G 128
size_t kws_any_scratch_bytes(size_t C,size_t M,size_t G){
    if(C<2||C>MAX_C||!M||M>MAX_M||G>MAX_G)return 0;
    return 2*C*(1+(M-1)*(G+1))*sizeof(double);
}
#define POS(a,k,c,g) ((a)[C+(((k)-1)*C+(c))*(G+1)+(g)])
int kws_any_completion(const float *p,size_t T,size_t C,uint16_t blank,size_t M,
                       size_t last,size_t G,void *scratch,size_t bytes,double *out){
    size_t need=kws_any_scratch_bytes(C,M,G);
    if(!need||!p||!T||T>SIZE_MAX/(C*sizeof(float))||blank>=C||!last||last>T||
       !scratch||bytes<need||(uintptr_t)scratch%_Alignof(double)||!out)return -1;
    double *ss=scratch;memset(ss,0,need);ss[blank]=1.;size_t stride=need/(2*sizeof(double)),cur=0;
    double accepted=0;
    for(size_t t=0;t<T;t++){
        double v[MAX_C],norm=0.;for(size_t c=0;c<C;c++){float z=p[t*C+c];if(!isfinite(z)||z<0)return -1;v[c]=z;norm+=z;}
        if(!isfinite(norm)||norm<=0)return -1;
        for(size_t c=0;c<C;c++)v[c]/=norm;
        double *a=ss+cur*stride,*b=ss+(cur^1)*stride;memset(b,0,stride*sizeof(double));double z=0;
        for(size_t c=0;c<C;c++)z+=a[c];
        b[blank]+=z*v[blank];
        for(size_t c=0;c<C;c++)if(c!=blank){
            b[c]+=a[c]*v[c];double w=(z-a[c])*v[c];if(w<0)w=0;
            if(M==1){if(t>=T-last)accepted+=w;else b[c]+=w;}
            else POS(b,1,c,0)+=w;
        }
        for(size_t k=1;k<M;k++){
            /* positive state k is consecutive emission count, saturated at M-1
               for an earlier completion outside the owned interval. */
            double tot=0,by[MAX_C]={0},byage[MAX_G+1]={0};
            for(size_t c=0;c<C;c++){
                for(size_t g=0;g<=G;g++){
                    double x=POS(a,k,c,g);by[c]+=x;byage[g]+=x;
                    if(c!=blank){
                        if(g<G)POS(b,k,c,g+1)+=x*v[c];else b[c]+=x*v[c];
                    }
                }
                tot+=by[c];
            }
            for(size_t g=0;g<=G;g++){
                double w=byage[g]*v[blank];
                if(g<G)POS(b,k,blank,g+1)+=w;else b[blank]+=w;
            }
            for(size_t c=0;c<C;c++)if(c!=blank){
                double w=(tot-by[c])*v[c];if(w<0)w=0;
                if(k+1==M&&t>=T-last)accepted+=w;
                else POS(b,k+1<M?k+1:M-1,c,0)+=w;
            }
        }
        cur^=1;
    }
    double rem=0,*a=ss+cur*stride;for(size_t i=0;i<stride;i++)rem+=a[i];
    if(!isfinite(accepted)||fabs(accepted+rem-1.)>1e-8)return -1;
    *out=accepted<0?0:accepted>1?1:accepted;return 0;
}
