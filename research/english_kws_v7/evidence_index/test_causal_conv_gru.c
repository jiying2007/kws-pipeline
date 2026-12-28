#include "causal_conv_gru.h"
#include <math.h>
#include <stdio.h>
#define CHECK(x) do {if(!(x)){fprintf(stderr,"failure line %d\n",__LINE__);return 1;}}while(0)
int main(void){
    static float conv[48*160*3], cb[48],ih[144*48],hh[144*48],bi[144],bh[144];
    kws_cg_weights w={conv,cb,ih,hh,bi,bh};kws_cg_state s;float x[160]={0},y[48];
    kws_cg_reset(&s);conv[0]=1;conv[1]=2;conv[2]=3;ih[96*48]=1;
    x[0]=1;CHECK(!kws_cg_tick(&s,&w,x,y));float expected=.5f*tanhf(3);CHECK(fabsf(y[0]-expected)<1e-6);
    x[0]=0;CHECK(!kws_cg_tick(&s,&w,x,y));expected=.5f*tanhf(2)+.5f*expected;CHECK(fabsf(y[0]-expected)<1e-6);
    CHECK(!kws_cg_tick(&s,&w,x,y));expected=.5f*tanhf(1)+.5f*expected;CHECK(fabsf(y[0]-expected)<1e-6);
    x[0]=NAN;CHECK(kws_cg_tick(&s,&w,x,y)==-1);CHECK(s.hidden[0]==y[0]);
    kws_cg_reset(&s);x[0]=0;CHECK(!kws_cg_tick(&s,&w,x,y));CHECK(y[0]==0);
    puts("PASS causal encoder");return 0;
}
