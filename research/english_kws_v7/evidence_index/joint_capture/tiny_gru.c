#include "tiny_gru.h"
#include <math.h>
#include <stdint.h>
static float sigmoid(float x){if(x>=0.f){float v=expf(-x);return 1.f/(1.f+v);}float v=expf(x);return v/(1.f+v);}
int kws_gru_run(const float *wi,const float *wh,const float *bi,const float *bh,const float *wo,const float *bo,
 const float *input,size_t frames,size_t outputs,int direction,float *state,float *result){
 if(!wi||!wh||!bi||!bh||!wo||!bo||!input||!state||!result||!outputs||outputs>KWS_GRU_MAX_OUTPUT||frames>SIZE_MAX/KWS_GRU_INPUT||frames>SIZE_MAX/outputs||(direction!=0&&direction!=1)||(direction&&outputs!=3))return -1;
 for(size_t t=0;t<frames;t++){
  const float *x=input+t*KWS_GRU_INPUT;float gi[3*KWS_GRU_HIDDEN],gh[3*KWS_GRU_HIDDEN],h[KWS_GRU_HIDDEN];
  for(size_t g=0;g<3*KWS_GRU_HIDDEN;g++){
   float i=bi[g],j=bh[g];
   for(size_t k=0;k<KWS_GRU_INPUT;k++)i+=wi[g*KWS_GRU_INPUT+k]*x[k];
   for(size_t k=0;k<KWS_GRU_HIDDEN;k++)j+=wh[g*KWS_GRU_HIDDEN+k]*state[k];
   gi[g]=i;gh[g]=j;
  }
  for(size_t k=0;k<KWS_GRU_HIDDEN;k++){
   float r=sigmoid(gi[k]+gh[k]),z=sigmoid(gi[KWS_GRU_HIDDEN+k]+gh[KWS_GRU_HIDDEN+k]);
   float n=tanhf(gi[2*KWS_GRU_HIDDEN+k]+r*gh[2*KWS_GRU_HIDDEN+k]);
   h[k]=(1.f-z)*n+z*state[k];
  }
  for(size_t k=0;k<KWS_GRU_HIDDEN;k++)state[k]=h[k];
  for(size_t j=0;j<outputs;j++){
   float y=bo[j];for(size_t k=0;k<KWS_GRU_HIDDEN;k++)y+=wo[j*KWS_GRU_HIDDEN+k]*h[k];
   result[t*outputs+j]=direction?(j<2?2.25f*tanhf(y):y):sigmoid(y);
  }
 }
 return 0;
}
