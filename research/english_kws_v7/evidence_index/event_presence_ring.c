#include "event_presence_ring.h"
#include <math.h>
#include <string.h>
void kws_presence_reset(kws_presence_ring *s) { if (s) memset(s,0,sizeof *s); }
size_t kws_presence_push(kws_presence_ring *s,const float *h,const float *w,float bias,float *out) {
    if (!s || !h || !w || !out || !isfinite(bias) || s->cursor>=KWS_PRESENCE_MAX_AGE || s->live>KWS_PRESENCE_MAX_AGE) return 0;
    double d=0.0;
    for (size_t i=0;i<KWS_PRESENCE_DIM;i++) {
        if (!isfinite(h[i]) || !isfinite(w[i])) return 0;
        d+=(double)h[i]*(double)w[i];
    }
    s->dot[s->cursor]=d;
    s->cursor=(s->cursor+1)%KWS_PRESENCE_MAX_AGE;
    if(s->live<KWS_PRESENCE_MAX_AGE) s->live++;
    double sum=0.0;
    for(size_t a=0;a<s->live;a++){
        size_t index=(s->cursor+KWS_PRESENCE_MAX_AGE-1-a)%KWS_PRESENCE_MAX_AGE;
        sum+=s->dot[index];
        out[a]=(float)(sum/(double)(a+1)+(double)bias);
    }
    return s->live;
}
