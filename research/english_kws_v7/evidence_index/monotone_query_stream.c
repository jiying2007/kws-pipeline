#include "monotone_query_stream.h"
#include <math.h>
static float addlog(float a,float b)
{
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    float x=a>b?a:b, y=a>b?b:a;
    return x+log1pf(expf(y-x));
}
int kws_mq_init(kws_mq_stream *s,float *state,size_t cap,size_t states,size_t max_ticks)
{
    if (!s || !state || !states || states>cap || max_ticks<states) return -1;
    s->state=state;s->states=states;s->max_ticks=max_ticks;s->ticks=0;s->log_count=0;
    for(size_t j=0;j<states;j++)state[j]=-INFINITY;
    return 0;
}
int kws_mq_push(kws_mq_stream *s,const float *local,size_t n,float *score)
{
    if(!s || !s->state || !local || !score || !s->states || n!=s->states || s->ticks>=s->max_ticks) return -1;
    for(size_t j=0;j<n;j++)if(!isfinite(local[j]))return -1;
    if(s->ticks==0)s->state[0]=local[0];
    else {
        /* right-to-left retains the previous tick's predecessor. */
        for(size_t j=n-1;j>0;j--)s->state[j]=local[j]+addlog(s->state[j],s->state[j-1]);
        s->state[0]+=local[0];
    }
    ++s->ticks;
    if(s->ticks<n)return 0;
    if(s->ticks>n)s->log_count+=logf((float)(s->ticks-1)/(float)(s->ticks-n));
    *score=(s->state[n-1]-s->log_count)/(float)s->ticks;
    return isfinite(*score)?1:-1;
}
