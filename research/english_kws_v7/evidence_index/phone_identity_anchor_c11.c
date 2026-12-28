#include "phone_identity_anchor_c11.h"
#include <math.h>
int kws_phone_anchor_tick(const float *z,size_t classes,const unsigned *states,size_t n,float scale,float *out){
 if(!z||classes<2||!states||!n||!out||!isfinite(scale)||scale<=0)return -1;
 for(size_t i=0;i<classes;i++)if(!isfinite(z[i]))return -1;
 for(size_t i=0;i<n;i++)if(states[i]>=classes)return -1;
 float max=z[1];for(size_t i=2;i<classes;i++)if(z[i]>max)max=z[i];
 float sum=0;for(size_t i=1;i<classes;i++)sum+=expf(z[i]-max);float lse=max+logf(sum);
 for(size_t j=0;j<n;j++){const unsigned i=states[j];float d=i?z[i]-z[0]:z[0]-lse;out[j]=scale*tanhf(d/scale);}
 return 0;
}
