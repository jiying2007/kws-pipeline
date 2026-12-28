#include "window_verifier_c11.h"
#include <math.h>
#include <stdio.h>
#define CHECK(x) do{if(!(x)){fprintf(stderr,"line %d\n",__LINE__);return 1;}}while(0)
int main(void){
 float x[16]={3,0,0,0,0,3,0,0,0,0,3,0,0,0,0,3},f[8],dp[4],sum[4];size_t c[4];uint8_t b[16];
 CHECK(!kws_wv_features(x,4,4,2,-1,f,dp,sum,c,b,16));float e[8]={2,-1,2,3,3,3,3,0};
 for(int i=0;i<8;i++)CHECK(fabsf(f[i]-e[i])<1e-6f);
 CHECK(kws_wv_features(x,4,4,2,-1,f,dp,sum,c,b,15)==-1);
 unsigned cols[2]={0,1};float mu[2]={0,0},sd[2]={1,1},w[2]={1,1},o;
 CHECK(!kws_wv_logit(f,cols,2,mu,sd,NULL,NULL,0,w,0,&o));CHECK(fabsf(o-1)<1e-6f);
 float hw[4]={1,0,0,1},hb[2]={0,0};CHECK(!kws_wv_logit(f,cols,2,mu,sd,hw,hb,2,w,0,&o));
 CHECK(fabsf(o-(tanhf(2)+tanhf(-1)))<1e-6f);
 puts("PASS same-window verifier");return 0;
}
