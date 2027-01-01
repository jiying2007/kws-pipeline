/* Fixed-size causal auxiliary neural readout. Input normalized 40-bin fbank + 9 query features.
 * Does not implement frontend, KWS event detector, quantization, or SSC305 validation. */
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <math.h>
#define W 48
#define Q 9
#define F 40
#define NWEIGHTS 15698
#define NRING (67*W)
typedef struct {float ring[NRING];uint32_t pos[5];} AuxState;
size_t aux_state_bytes(void){return sizeof(AuxState);}
size_t aux_weight_count(void){return NWEIGHTS;}
void aux_reset(AuxState *s){memset(s,0,sizeof(*s));}
static float relu(float x){return x>0?x:0;}
void aux_step(const float *weights,AuxState *s,const float*x,const float*q,float *out){
 float v[W],dw[W],p[W];const float *w=weights,*bias=w+W*(F+Q);
 for(int i=0;i<W;i++){float a=bias[i];for(int j=0;j<F;j++)a+=w[i*(F+Q)+j]*x[j];for(int j=0;j<Q;j++)a+=w[i*(F+Q)+F+j]*q[j];v[i]=relu(a);}
 w=bias+W;int off=0;
 for(int block=0;block<5;block++){
  int d=1<<block,L=2*d+1;float *ring=s->ring+off;uint32_t t=s->pos[block];memcpy(ring+t*W,v,sizeof(v));
  bias=w+3*W;
  for(int i=0;i<W;i++){float a=bias[i];a+=w[i*3]*ring[((t+L-2*d)%L)*W+i];a+=w[i*3+1]*ring[((t+L-d)%L)*W+i];a+=w[i*3+2]*ring[t*W+i];dw[i]=a;}
  w=bias+W;bias=w+W*W;
  for(int i=0;i<W;i++){float a=bias[i];for(int j=0;j<W;j++)a+=w[i*W+j]*dw[j];p[i]=a;}
  const float *gamma=bias+W,*beta=gamma+W;double mean=0,variance=0;for(int i=0;i<W;i++)mean+=p[i];mean/=W;for(int i=0;i<W;i++){double z=p[i]-mean;variance+=z*z;}variance/=W;double inv=1/sqrt(variance+1e-5);
  for(int i=0;i<W;i++)v[i]+=relu((float)((p[i]-mean)*inv)*gamma[i]+beta[i]);
  w=beta+W;s->pos[block]=(t+1)%L;off+=L*W;
 }
 for(int k=0;k<2;k++){float a=w[W];for(int j=0;j<W;j++)a+=w[j]*v[j];out[k]=a;w+=W+1;}
}
void aux_process(const float *w,AuxState*s,const float*x,const float*q,float*out,size_t n){
 for(size_t i=0;i<n;i++)aux_step(w,s,x+i*F,q,out+i*2);
}
