#include "ctc_readout_c11.h"
#include <math.h>
#include <stdint.h>
int kws_ctc_logpost(const float *hidden,size_t dim,const float *weights,const float *bias,size_t classes,float *out,size_t cap)
{
    if(!hidden||!weights||!bias||!out||!dim||classes<2||cap<classes||classes>SIZE_MAX/dim)return -1;
    for(size_t j=0;j<dim;j++)if(!isfinite(hidden[j]))return -1;
    float max=-INFINITY;
    for(size_t i=0;i<classes;i++){
        float x=bias[i];for(size_t j=0;j<dim;j++)x+=hidden[j]*weights[i*dim+j];
        if(!isfinite(x))return -1;
        out[i]=x;if(x>max)max=x;
    }
    float sum=0;for(size_t i=0;i<classes;i++)sum+=expf(out[i]-max);
    if(!isfinite(sum)||sum<1)return -1;
    float norm=logf(sum);for(size_t i=0;i<classes;i++)out[i]=(out[i]-max)-norm;
    return 0;
}
