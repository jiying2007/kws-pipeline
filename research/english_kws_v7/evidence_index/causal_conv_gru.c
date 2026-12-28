#include "causal_conv_gru.h"
#include <math.h>
#include <string.h>
void kws_cg_reset(kws_cg_state *s){if(s)memset(s,0,sizeof(*s));}
static float logistic(float x){return x>=0?1/(1+expf(-x)):expf(x)/(1+expf(x));}
int kws_cg_tick(kws_cg_state *s,const kws_cg_weights *w,const float *x,float *out)
{
    if(!s||!w||!x||!out||!w->conv||!w->conv_bias||!w->ih||!w->hh||!w->bi||!w->bh)return -1;
    for(int d=0;d<KWS_CG_D;d++)if(!isfinite(x[d]))return -1;
    float a[KWS_CG_H],ip[3*KWS_CG_H],hp[3*KWS_CG_H],next[KWS_CG_H];
    for(int i=0;i<KWS_CG_H;i++){
        float v=w->conv_bias[i];const float *p=w->conv+i*KWS_CG_D*3;
        for(int d=0;d<KWS_CG_D;d++)v+=p[d*3]*s->history[0][d]+p[d*3+1]*s->history[1][d]+p[d*3+2]*x[d];
        a[i]=fmaxf(v,0);
    }
    for(int i=0;i<3*KWS_CG_H;i++){
        float u=w->bi[i],v=w->bh[i];
        for(int j=0;j<KWS_CG_H;j++){u+=a[j]*w->ih[i*KWS_CG_H+j];v+=s->hidden[j]*w->hh[i*KWS_CG_H+j];}
        ip[i]=u;hp[i]=v;
    }
    for(int j=0;j<KWS_CG_H;j++){
        float r=logistic(ip[j]+hp[j]),z=logistic(ip[j+KWS_CG_H]+hp[j+KWS_CG_H]);
        float n=tanhf(ip[j+2*KWS_CG_H]+r*hp[j+2*KWS_CG_H]);
        next[j]=(1-z)*n+z*s->hidden[j];
        if(!isfinite(next[j]))return -1;
    }
    memcpy(s->history[0],s->history[1],sizeof(s->history[0]));
    memcpy(s->history[1],x,sizeof(s->history[1]));
    memcpy(s->hidden,next,sizeof(next));memcpy(out,next,sizeof(next));
    return 0;
}
