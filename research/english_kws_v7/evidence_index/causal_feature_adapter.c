#include "causal_feature_adapter.h"
#include <math.h>
#include <string.h>
void kws_adapter_reset(kws_adapter_state *s){if(s)memset(s,0,sizeof(*s));}
int kws_adapter_step(kws_adapter_state *s,const kws_adapter_weights *w,const float *in,float *out){
 if(!s||!w||!in||!out||!w->down_weight||!w->down_bias||!w->temporal_weight||!w->temporal_bias||!w->up_weight||!w->up_bias)return -1;
 float h[KWS_ADAPTER_WIDTH],v[KWS_ADAPTER_WIDTH];
 for(size_t i=0;i<KWS_ADAPTER_IN;i++)if(!isfinite(in[i]))return -1;
 for(size_t i=0;i<KWS_ADAPTER_WIDTH;i++){
  float z=w->down_bias[i];
  for(size_t j=0;j<KWS_ADAPTER_IN;j++)z+=in[j]*w->down_weight[i*KWS_ADAPTER_IN+j];
  h[i]=fmaxf(0,z);
 }
 for(size_t i=0;i<KWS_ADAPTER_WIDTH;i++){
  const float *k=w->temporal_weight+3*i;
  v[i]=fmaxf(0,w->temporal_bias[i]+k[0]*s->history[0][i]+k[1]*s->history[1][i]+k[2]*h[i]);
 }
 for(size_t i=0;i<KWS_ADAPTER_STAGE;i++){
  float z=w->up_bias[i];
  for(size_t j=0;j<KWS_ADAPTER_WIDTH;j++)z+=v[j]*w->up_weight[i*KWS_ADAPTER_WIDTH+j];
  out[i]=in[i]+z;
 }
 if(in!=out)memcpy(out+KWS_ADAPTER_STAGE,in+KWS_ADAPTER_STAGE,(KWS_ADAPTER_IN-KWS_ADAPTER_STAGE)*sizeof(float));
 memcpy(s->history[0],s->history[1],sizeof(h));memcpy(s->history[1],h,sizeof(h));return 0;
}
