#include "aligned_event_evidence_c11.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
int main(void){
 double lp[]={-3,-1,-2,-3,-2,-1},x[]={1,2},occ[]={1,0,0,1},mu[]={0},sd[]={1},w[]={0,1,-1},b[]={0,0,0},out[30],scratch[19];unsigned p[]={1,2};uint8_t present[]={0,1,1};
 assert(kws_aev_reduce(lp,x,2,1,3,p,2,occ,mu,sd,w,b,present,out,scratch,19)==0);
 assert(fabs(out[0]+1)<1e-12&&fabs(out[1]-1)<1e-12&&fabs(out[2]+.5)<1e-12&&fabs(out[3]+1)<1e-12&&fabs(out[12]+1)<1e-12);
 assert(kws_aev_reduce(lp,x,2,1,3,p,2,occ,mu,sd,w,b,present,out,scratch,18)!=0);
 unsigned cols[]={0};double mm[]={0},ss[]={1},hw[]={1},hb[]={0},ow[]={1},v;
 assert(kws_aev_logit(out,30,cols,1,mm,ss,hw,hb,1,ow,0,&v)==0);assert(fabs(v-tanh(-1))<1e-12);
 puts("PASS");return 0;
}
