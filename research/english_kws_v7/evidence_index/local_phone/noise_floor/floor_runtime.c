#include "floor_runtime.h"
#include <string.h>
void kws_floor_reset(kws_floor_state *st){memset(st,0,sizeof(*st));}
void kws_floor_process(kws_floor_state *st,const float *x,float *out,size_t frames){
    for(size_t t=0;t<frames;t++){
        for(size_t k=0;k<KWS_FLOOR_BANDS;k++){
            float v=x[t*KWS_FLOOR_BANDS+k];
            if(!st->initialized) st->floor[k]=v;
            else st->floor[k]+=(v>st->floor[k]?0.015f:0.20f)*(v-st->floor[k]);
            out[t*KWS_FLOOR_BANDS+k]=st->floor[k];
        }
        st->initialized=1;
    }
}
