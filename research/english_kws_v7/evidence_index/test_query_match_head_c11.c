#include "query_match_head_c11.h"
#include <math.h>
#include <stdio.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"line %d failed\n",__LINE__);return 1; } } while(0)
int main(void)
{
    float E[7*2]={0},P[7*2]={0},N[7*2]={0},emb[4*2],q[2],s[4];
    unsigned tok[2]={1,2};E[2]=1;E[5]=2;
    CHECK(kws_qm_prepare(E,P,N,4,2,tok,2,emb,8)==0);
    CHECK(fabsf(emb[2]-tanhf(1.f))<1e-6f);
    CHECK(fabsf(emb[5]-tanhf(2.f))<1e-6f);
    CHECK(kws_qm_prepare(E,P,N,4,2,tok,2,emb,7)==-1);
    float A[4]={1,0,0,1},b[2]={0,0},a[2]={1,2};
    CHECK(kws_qm_acoustic(A,b,2,2,a,q,2)==0);
    CHECK(kws_qm_local(q,emb,2,4,s,4)==0);
    CHECK(fabsf(s[1]-3.f*tanhf(1.f)*tanhf(1.f))<1e-6f);
    CHECK(fabsf(s[2]-3.f*tanhf(2.f)*tanhf(2.f))<1e-6f);
    puts("query_match_head_c11 PASS");return 0;
}
