#include "monotone_query_stream.h"
#include <math.h>
#include <stdio.h>
#define CHECK(x) do { if (!(x)) { fprintf(stderr,"line %d failed\n",__LINE__);return 1; } } while(0)
int main(void)
{
    kws_mq_stream s;float state[4],score=0;float x[4];
    CHECK(kws_mq_init(&s,state,4,4,12)==0);
    for(size_t t=1;t<=12;t++){
        for(size_t j=0;j<4;j++)x[j]=2.5f;
        int rc=kws_mq_push(&s,x,4,&score);
        CHECK(rc==(t<4?0:1));if(t>=4)CHECK(fabsf(score-2.5f)<1e-5f);
    }
    CHECK(kws_mq_push(&s,x,4,&score)==-1);
    CHECK(kws_mq_init(&s,state,4,3,5)==0);
    x[0]=NAN;CHECK(kws_mq_push(&s,x,3,&score)==-1);CHECK(s.ticks==0);
    x[0]=0;x[1]=1;x[2]=2;CHECK(kws_mq_push(&s,x,3,&score)==0);
    CHECK(kws_mq_push(&s,x,3,&score)==0);
    CHECK(kws_mq_push(&s,x,3,&score)==1);CHECK(fabsf(score-1.0f)<1e-6f);
    CHECK(kws_mq_init(&s,state,3,4,12)==-1);
    puts("monotone_query_stream PASS");return 0;
}
