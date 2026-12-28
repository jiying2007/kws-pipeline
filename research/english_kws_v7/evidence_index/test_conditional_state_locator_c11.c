#include "conditional_state_locator_c11.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
int main(void){
 unsigned ph[]={1,1};double e[9]={0},work[15],occ[3],mass;
 assert(kws_csl_state(e,3,ph,2,0,work,15,occ,&mass)==0);
 assert(fabs(mass)<1e-12&&fabs(occ[0]-1)<1e-12&&occ[1]==0&&occ[2]==0);
 assert(kws_csl_state(e,2,ph,2,0,work,15,occ,&mass)!=0);
 assert(kws_csl_state(e,3,ph,2,0,work,14,occ,&mass)!=0);
 float w[24]={0},mu[1]={1},sd[1]={2};double proj[6],lp[9]={0},x[3]={3,4,5};
 assert(kws_csl_prepare(w,mu,sd,1,3,ph,2,proj,6)==0);
 assert(kws_csl_energies(lp,x,3,1,3,ph,2,proj,e,9)==0);
 for(size_t i=0;i<9;i++)assert(e[i]==0);
 sd[0]=0;assert(kws_csl_prepare(w,mu,sd,1,3,ph,2,proj,6)!=0);
 puts("PASS");return 0;
}
