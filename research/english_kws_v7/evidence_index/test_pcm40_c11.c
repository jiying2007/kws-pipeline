#include "pcm40_c11.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"failure line %d\n",__LINE__);return 1;}}while(0)
typedef struct{float y[3][160];uint64_t end[3];size_t n;} output;
static int emit(void *v,const float *x,uint64_t end){output *o=v;if(o->n>=3)return -1;memcpy(o->y[o->n],x,160*sizeof(float));o->end[o->n++]=end;return 0;}
int main(void){
    kws_pcm40_tables t;kws_pcm40_state s;int16_t p[2200];output a={0},b={0};
    kws_pcm40_init_tables(&t);kws_pcm40_reset(&s);for(size_t i=0;i<2200;i++)p[i]=1000;
    CHECK(!kws_pcm40_push(&s,&t,p,2200,emit,&a));
    CHECK(a.n==3&&a.end[0]==880&&a.end[1]==1520&&a.end[2]==2160);
    for(size_t i=0;i<3;i++)for(int j=0;j<160;j++)CHECK(fabsf(a.y[i][j]-logf(0x1p-23f))<1e-6f);
    kws_pcm40_reset(&s);for(size_t i=0;i<2200;i++)p[i]=(int16_t)((i*137)%12001-6000);
    a.n=0;CHECK(!kws_pcm40_push(&s,&t,p,2200,emit,&a));kws_pcm40_reset(&s);
    for(size_t i=0;i<2200;i+=113)CHECK(!kws_pcm40_push(&s,&t,p+i,2200-i<113?2200-i:113,emit,&b));
    CHECK(a.n==b.n&&!memcmp(a.y,b.y,sizeof(a.y))&&!memcmp(a.end,b.end,sizeof(a.end)));
    puts("PASS PCM40 streaming");return 0;
}
