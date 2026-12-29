/* Known bug reproducer for pinned baseline, not a production pass. */
#include "adaptive_endpoint.h"
#include <stdio.h>
#define CHECK(V) do{if(!(V)){fprintf(stderr,"line %d\n",__LINE__);return 1;}}while(0)
int main(void){
 kws_adaptive_endpoint s;kws_endpoint_segment r;
 for(int speech=0;speech<2;speech++){
  CHECK(kws_adaptive_init(&s,10)==0);unsigned found=0;uint64_t expected[]={89600,147200,204800};
  for(int i=0;i<700;i++){
   double db=i<100?-60.:(speech&&i>=400&&i<420?-27.:-45.);
   int v=kws_adaptive_step(&s,db,&r);CHECK(v>=0);
   if(v){CHECK(found<3&&r.cut==expected[found]&&r.reason==2);found++;}
  }CHECK(found==3);
 }
 for(int warm=0;warm<2;warm++){
  CHECK(kws_adaptive_init(&s,10)==0);unsigned found=0;int lead=warm?100:4;
  for(int i=0;i<lead+41;i++){
   double db=i<lead||i>=lead+21?-60.:-35.;
   int v=kws_adaptive_step(&s,db,&r);CHECK(v>=0);
   if(v){CHECK(warm&&r.cut==41920&&r.reason==1);found++;}
  }CHECK(found==(unsigned)warm);
 }
 return 0;
}
