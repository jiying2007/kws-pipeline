#include "query_match_head_c11.h"
#include <math.h>
#include <stdint.h>
int kws_qm_prepare(const float *E,const float *P,const float *N,size_t vocab,size_t dim,
                   const unsigned *tokens,size_t n,float *emb,size_t cap)
{
    if(!E||!P||!N||!tokens||!emb||vocab<2||vocab>SIZE_MAX-3||!dim||n==0||n>SIZE_MAX-2
       || n+2>cap/dim || (vocab+3)>SIZE_MAX/dim)return -1;
    for(size_t j=0;j<n;j++)if(!tokens[j]||tokens[j]>=vocab)return -1;
    for(size_t j=0;j<n+2;j++){
        size_t cur=j==0?vocab:j==n+1?vocab+1:tokens[j-1];
        size_t prev=j==0?vocab+2:j==1?vocab:tokens[j-2];
        size_t next=j==n+1?vocab+2:j==n?vocab+1:tokens[j];
        for(size_t k=0;k<dim;k++){
            float v=E[cur*dim+k]+0.5f*(P[prev*dim+k]+N[next*dim+k]);
            if(!isfinite(v))return -1;
            emb[j*dim+k]=tanhf(v);
        }
    }
    return 0;
}
int kws_qm_acoustic(const float *A,const float *b,size_t h,size_t d,
                    const float *x,float *out,size_t cap)
{
    if(!A||!b||!x||!out||!h||!d||cap<d||h>SIZE_MAX/d)return -1;
    for(size_t j=0;j<d;j++){
        float z=b[j];
        for(size_t i=0;i<h;i++)z+=x[i]*A[i*d+j];
        if(!isfinite(z))return -1;
        out[j]=tanhf(z);
    }
    return 0;
}
int kws_qm_local(const float *x,const float *q,size_t d,size_t l,float *scores,size_t cap)
{
    if(!x||!q||!scores||!d||!l||cap<l||l>SIZE_MAX/d)return -1;
    for(size_t j=0;j<l;j++){
        float z=0;for(size_t i=0;i<d;i++)z+=x[i]*q[j*d+i];
        z*=3.f;if(!isfinite(z))return -1;scores[j]=z;
    }
    return 0;
}
