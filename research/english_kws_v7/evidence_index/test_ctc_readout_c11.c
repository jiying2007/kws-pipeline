#include "ctc_readout_c11.h"
#include <math.h>
#include <stdio.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"failure line %d\n",__LINE__);return 1;}}while(0)
int main(void){
 float h[2]={1,2},w[6]={0,0,0,0,0,0},b[3]={0,0,0},p[3];
 CHECK(!kws_ctc_logpost(h,2,w,b,3,p,3));for(int i=0;i<3;i++)CHECK(fabsf(p[i]+logf(3))<1e-6f);
 b[0]=1000;b[1]=999;b[2]=-1000;CHECK(!kws_ctc_logpost(h,2,w,b,3,p,3));
 CHECK(fabsf(expf(p[0])+expf(p[1])+expf(p[2])-1)<1e-6f&&p[0]>p[1]&&p[1]>p[2]);
 CHECK(kws_ctc_logpost(h,2,w,b,3,p,2)==-1);h[0]=NAN;CHECK(kws_ctc_logpost(h,2,w,b,3,p,3)==-1);
 puts("PASS stable CTC readout");return 0;
}
