/* Host-only inference kernel for the dedicated fixed-bank MLP.
 * 8 bins x 64 features, 64 hidden ReLU, two distinct outputs.
 * Features must already have TRAIN-frozen transform/standardization. */
#include <stddef.h>
void fixed_head(const float *x,const float *w0,const float *b0,const float *w1,const float *b1,float out[2]){
    float h[64];
    for(size_t j=0;j<64;j++){
        float v=b0[j];
        for(size_t i=0;i<512;i++)v+=w0[j*512+i]*x[i];
        h[j]=v>0.f?v:0.f;
    }
    for(size_t j=0;j<2;j++){
        float v=b1[j];for(size_t i=0;i<64;i++)v+=w1[j*64+i]*h[i];out[j]=v;
    }
}
