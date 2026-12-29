#include "causal_feature_adapter.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#define CHECK(v) do {if(!(v)){fprintf(stderr,"line %d\n",__LINE__);return 1;}}while(0)
int main(void){
 static float dw[416*32],db[32],tw[32*3],tb[32],uw[256*32],ub[256];
 float in[416],out[416];for(int i=0;i<416;i++)in[i]=(float)i/416;
 kws_adapter_weights w={dw,db,tw,tb,uw,ub};kws_adapter_state s;kws_adapter_reset(&s);
 CHECK(kws_adapter_step(&s,&w,in,out)==0);CHECK(memcmp(in,out,sizeof(in))==0);
 dw[0]=1;tw[1]=1;uw[0]=1;in[0]=1;
 kws_adapter_reset(&s);CHECK(kws_adapter_step(&s,&w,in,out)==0);CHECK(out[0]==1);
 in[0]=2;CHECK(kws_adapter_step(&s,&w,in,out)==0);CHECK(out[0]==3);
 CHECK(memcmp(in+256,out+256,160*sizeof(float))==0);
 in[0]=NAN;CHECK(kws_adapter_step(&s,&w,in,out)==-1);
 return 0;
}
