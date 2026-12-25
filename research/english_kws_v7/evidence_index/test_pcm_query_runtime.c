#include "pcm_query_runtime.h"
#include <math.h>
#include <stdio.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"failure line %d\n",__LINE__);return 1;}}while(0)
static int emit(void *v,const float *s,size_t w,const float *l,size_t n,uint64_t end){
    size_t *ticks=v;
    if(w!=4||n!=2||l[0]!=0||l[1]!=0||end!=880+640*(*ticks))return -1;
    if(*ticks==0&&s[1]!=-INFINITY)return -1;
    if(*ticks>0&&s[1]!=0)return -1;
    ++*ticks;return 0;
}
int main(void){
    static float conv[48*160*3],cb[48],ih[144*48],hh[144*48],bi[144],bh[144],A[48*43],b[43],emb[2*43],mu[160],sd[160],rows[8],counts[4],local[2],scores[4];
    static kws_pcm40_tables tables;int16_t pcm[2200]={0};size_t ticks=0;
    for(int i=0;i<160;i++)sd[i]=1;
    kws_pcm40_init_tables(&tables);
    kws_qr_runtime r={0};r.tables=&tables;r.weights=(kws_cg_weights){conv,cb,ih,hh,bi,bh};r.mu=mu;r.sd=sd;r.A=A;r.b=b;r.embedding=emb;r.local=local;r.scores=scores;r.emit=emit;r.ctx=&ticks;
    CHECK(!kws_mq_ring_init(&r.ring,rows,8,counts,4,2,4));CHECK(!kws_qr_reset(&r));
    CHECK(!kws_qr_push(&r,pcm,500));CHECK(!kws_qr_push(&r,pcm+500,1700));CHECK(ticks==3);
    ticks=0;CHECK(!kws_qr_reset(&r));CHECK(!kws_qr_push(&r,pcm,2200));CHECK(ticks==3);
    sd[0]=0;CHECK(kws_qr_reset(&r)==-1);
    puts("PASS composed PCM query runtime");return 0;
}
