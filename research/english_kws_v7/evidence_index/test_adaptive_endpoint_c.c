#include "adaptive_endpoint.h"
#include <math.h>
#include <stdio.h>
#define CHECK(V) do{if(!(V)){fprintf(stderr,"failure line %d\n",__LINE__);return 1;}}while(0)
int main(void){
 kws_adaptive_endpoint s; kws_endpoint_segment r;
 CHECK(kws_adaptive_init(&s,0)==-1);CHECK(kws_adaptive_init(&s,10)==0);
 CHECK(kws_adaptive_step(&s,NAN,&r)==-1);CHECK(s.clock==0);
 for(int i=0;i<50;i++)CHECK(kws_adaptive_step(&s,-30.,&r)==0);
 for(int i=0;i<15;i++)CHECK(kws_adaptive_step(&s,-12.,&r)==0);
 for(int i=0;i<9;i++)CHECK(kws_adaptive_step(&s,-30.,&r)==0);
 CHECK(kws_adaptive_step(&s,-30.,&r)==1);
 CHECK(r.start==44*320&&r.cut==75*320&&r.last==65*320&&r.reason==1);
 for(int i=0;i<500;i++)CHECK(kws_adaptive_step(&s,-30.,&r)==0);
 CHECK(s.n==100);
 for(int i=1;i<100;i++)CHECK(s.sorted[i-1]<=s.sorted[i]);
 CHECK(kws_adaptive_init(&s,3)==0);
 for(int i=0;i<25;i++)CHECK(kws_adaptive_step(&s,-45.,&r)==0);
 for(int i=0;i<10;i++)CHECK(kws_adaptive_step(&s,-20.,&r)==0);
 for(int i=0;i<2;i++)CHECK(kws_adaptive_step(&s,-45.,&r)==0);
 CHECK(kws_adaptive_step(&s,-45.,&r)==1);
 CHECK(r.start==19*320&&r.cut==38*320&&r.last==35*320);
 return 0;
}
