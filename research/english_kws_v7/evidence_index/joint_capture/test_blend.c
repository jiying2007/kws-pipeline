#include "blend.h"
#include <stdio.h>
#include <stdlib.h>
#include <limits.h>
int main(void){
 const int16_t edge[]={INT16_MIN,INT16_MIN+1,-30001,-2,-1,0,1,2,30001,INT16_MAX-1,INT16_MAX};
 unsigned long checks=0;
 for(int a=INT16_MIN;a<=INT16_MAX;a++){
  if(kws_blend_3_1(a,a)!=a)return 1;
  for(unsigned i=0;i<sizeof(edge)/sizeof(edge[0]);i++){
   int b=edge[i],y=kws_blend_3_1(a,b),n=3*a+b;
   if(y<(a<b?a:b)||y>(a>b?a:b)||abs(4*y-n)>2)return 2;
   if(abs(4*y-n)==2 && abs(4*y)<=abs(n))return 3;
   if(a>INT16_MIN&&b>INT16_MIN&&y!=-kws_blend_3_1(-a,-b))return 4;
   checks++;
  }
 }
 printf("%lu extreme-grid checks; identity 65536\n",checks);return 0;
}
