#include "multistart_query.h"
#include "monotone_query_stream.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"failure line %d\n",__LINE__);return 1;}}while(0)
static int exercise(size_t n,size_t w)
{
    float x[37][8],rows[8*19],counts[19],scores[19],oracle[8];
    kws_mq_ring ring;CHECK(!kws_mq_ring_init(&ring,rows,8*19,counts,19,n,w));
    for(size_t t=0;t<37;t++)for(size_t j=0;j<n;j++)x[t][j]=(float)((int)((t*13+j*7+t*j)%31)-15)/7;
    for(size_t t=0;t<37;t++){
        CHECK(!kws_mq_ring_push(&ring,x[t],n,scores,19));
        for(size_t a=1;a<=w;a++){
            if(a>t+1||a<n){CHECK(scores[a-1]==-INFINITY);continue;}
            kws_mq_stream m;float s=0;
            CHECK(!kws_mq_init(&m,oracle,8,n,w));
            for(size_t k=t+1-a;k<=t;k++)CHECK(kws_mq_push(&m,x[k],n,&s)>=0);
            CHECK(scores[a-1]==s);
        }
        float bad[8]={NAN};size_t c=ring.cursor,l=ring.live;
        CHECK(kws_mq_ring_push(&ring,bad,n,scores,19)==-1);
        CHECK(c==ring.cursor&&l==ring.live);
    }
    return 0;
}
int main(void)
{
    CHECK(!exercise(1,1));CHECK(!exercise(1,19));CHECK(!exercise(2,3));CHECK(!exercise(8,19));
    float rows[6],c[3],s[3],a[2]={1,1},b[2]={2,2};
    kws_mq_ring r;CHECK(kws_mq_ring_init(&r,rows,5,c,3,2,3)==-1);
    CHECK(!kws_mq_ring_init(&r,rows,6,c,3,2,3));
    CHECK(!kws_mq_ring_push(&r,a,2,s,3));CHECK(!kws_mq_ring_push(&r,b,2,s,3));CHECK(!kws_mq_ring_push(&r,b,2,s,3));
    CHECK(fabsf(s[1]-2)<1e-6f&&fabsf(s[2]-5.0f/3)<1e-6f&&s[1]>s[2]);
    puts("PASS exact age ring");return 0;
}
