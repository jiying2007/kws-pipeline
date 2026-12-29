#include "continuous_pcen.h"
#include <math.h>
#include <stdio.h>
#define CHECK(x) do {if(!(x)){fprintf(stderr,"line %d\n",__LINE__);return 1;}}while(0)
int main(void){
 kws_english_pcen a,b;double e[51*80];float x[51*80],y[51*80],z[80];
 for(int i=0;i<51*80;i++)e[i]=(i<50*80?1.:32.)*1073741824.;
 kws_english_pcen_reset(&a);kws_english_pcen_reset(&b);
 CHECK(kws_english_pcen_push(&a,e,51,x)==0);
 CHECK(kws_english_pcen_push(&b,e,17,y)==0);CHECK(kws_english_pcen_push(&b,e+17*80,34,y+17*80)==0);
 for(int i=0;i<51*80;i++)CHECK(x[i]==y[i]);
 kws_english_pcen_reset(&b);CHECK(kws_english_pcen_push(&b,e+50*80,1,z)==0);
 CHECK(fabs(x[50*80]-3.0843)<.001);CHECK(fabs(z[0]-.3384)<.001);
 e[0]=-1.;CHECK(kws_english_pcen_push(&b,e,1,z)==-1);
 return 0;
}
