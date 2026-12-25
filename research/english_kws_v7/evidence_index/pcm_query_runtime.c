#include "pcm_query_runtime.h"
#include "query_match_head_c11.h"
#include <math.h>
static int tick(void *v,const float *features,uint64_t end)
{
    kws_qr_runtime *r=v;
    float x[KWS_CG_D],h[KWS_CG_H],p[KWS_QR_DIM];
    for(size_t i=0;i<KWS_CG_D;i++)x[i]=(features[i]-r->mu[i])/r->sd[i];
    if(kws_cg_tick(&r->encoder,&r->weights,x,h))return -1;
    if(kws_qm_acoustic(r->A,r->b,KWS_CG_H,KWS_QR_DIM,h,p,KWS_QR_DIM))return -1;
    if(kws_qm_local(p,r->embedding,KWS_QR_DIM,r->ring.states,r->local,r->ring.states))return -1;
    if(kws_mq_ring_push(&r->ring,r->local,r->ring.states,r->scores,r->ring.window))return -1;
    return r->emit(r->ctx,r->scores,r->ring.window,r->local,r->ring.states,end);
}
int kws_qr_reset(kws_qr_runtime *r)
{
    if(!r||!r->tables||!r->mu||!r->sd||!r->A||!r->b||!r->embedding||!r->local||!r->scores||!r->emit||
       !r->weights.conv||!r->weights.conv_bias||!r->weights.ih||!r->weights.hh||!r->weights.bi||!r->weights.bh||
       !r->ring.rows||!r->ring.counts||!r->ring.states||r->ring.window<r->ring.states)return -1;
    for(size_t i=0;i<KWS_CG_D;i++)if(!isfinite(r->mu[i])||!isfinite(r->sd[i])||r->sd[i]<=0)return -1;
    kws_pcm40_reset(&r->pcm);kws_cg_reset(&r->encoder);
    /* Ring count table already initialized by kws_mq_ring_init. */
    r->ring.cursor=0;r->ring.live=0;
    return 0;
}
int kws_qr_push(kws_qr_runtime *r,const int16_t *pcm,size_t count)
{
    if(!r||!r->tables||!r->emit)return -1;
    return kws_pcm40_push(&r->pcm,r->tables,pcm,count,tick,r);
}
