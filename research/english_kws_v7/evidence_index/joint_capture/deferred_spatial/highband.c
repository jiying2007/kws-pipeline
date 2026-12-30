/* Complementary raw-high-band path. Fixed 17 tap windowed-sinc correction.
 * Inputs already have equal 4-sample delay. Output adds 8 samples equally.
 */
#include <stdint.h>
#include <stddef.h>
#include <math.h>
static const double h[17]={-0.0018725211670902755,0.0030766971316153807,0.010843204057061974,0.,-0.040902339055576796,-0.044692984361066966,0.081011737060229766,0.29237130872031336,0.40032979522902717,0.29237130872031336,0.081011737060229766,-0.044692984361066966,-0.040902339055576796,0.,0.010843204057061974,0.0030766971316153807,-0.0018725211670902755};
int protect_highband(const int16_t*raw,const int16_t*enh,size_t n,int16_t*out){
 if(!raw||!enh||!out)return -1;
 for(size_t t=0;t<n;t++){double v=t>=8?raw[t-8]:0.;
  for(size_t j=0;j<17&&j<=t;j++)v+=h[j]*((double)enh[t-j]-(double)raw[t-j]);
  v=nearbyint(v);if(v>32767)v=32767;if(v< -32768)v=-32768;out[t]=(int16_t)v;
 }return 0;
}
