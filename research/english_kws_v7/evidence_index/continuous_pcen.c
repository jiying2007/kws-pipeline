/* Same PCEN-lite recurrence as pinned main training/frontend.py, English geometry adapter. */
#include "continuous_pcen.h"
#include <math.h>
#include <string.h>
void kws_english_pcen_reset(kws_english_pcen *s){if(s)memset(s,0,sizeof(*s));}
int kws_english_pcen_push(kws_english_pcen *s,const double *e,size_t frames,float *out){
 if(!s||(!e&&frames)||(!out&&frames)||frames>((size_t)-1)/80)return -1;
 for(size_t t=0;t<frames;t++){
  for(size_t i=0;i<80;i++)if(!isfinite(e[t*80+i])||e[t*80+i]<0.)return -1;
  for(size_t i=0;i<80;i++){
   double v=e[t*80+i]/1073741824.;
   s->smooth[i]=s->initialized?.975*s->smooth[i]+.025*v:v;
   out[t*80+i]=(float)(sqrt(v/pow(1e-6+s->smooth[i],.98)+2.)-sqrt(2.));
  }
  s->initialized=1;
 }
 return 0;
}
