#include "window_verifier_c11.h"
#include <math.h>
#include <stdint.h>
int kws_wv_features(const float *local,size_t T,size_t S,float query,float ctc,float *f,
                    float *dp,float *sum,size_t *count,uint8_t *back,size_t cap)
{
    if(!local||!f||!dp||!sum||!count||!back||S<3||T<S||T>SIZE_MAX/S||cap<T*S||!isfinite(query)||!isfinite(ctc))return -1;
    for(size_t i=0;i<T*S;i++)if(!isfinite(local[i]))return -1;
    for(size_t j=0;j<S;j++){dp[j]=-INFINITY;sum[j]=0;count[j]=0;back[j]=0;}
    dp[0]=local[0];
    for(size_t t=1;t<T;t++){
        for(size_t j=S-1;j>0;j--){uint8_t advance=(uint8_t)(dp[j-1]>dp[j]);back[t*S+j]=advance;dp[j]=local[t*S+j]+(advance?dp[j-1]:dp[j]);}
        back[t*S]=0;dp[0]+=local[t*S];
    }
    size_t j=S-1;
    for(size_t t=T;t>0;t--){sum[j]+=local[(t-1)*S+j];count[j]++;if(t>1&&back[(t-1)*S+j]){if(!j)return -1;j--;}}
    if(j)return -1;
    for(j=0;j<S;j++){if(!count[j])return -1;sum[j]/=(float)count[j];}
    float mean=0,min=INFINITY;for(j=1;j+1<S;j++){mean+=sum[j];min=fminf(min,sum[j]);}mean/=(float)(S-2);
    float var=0;for(j=1;j+1<S;j++){float z=sum[j]-mean;var+=z*z;}var/=(float)(S-2);
    f[0]=query;f[1]=ctc;f[2]=(float)T/(float)(S-2);f[3]=mean;f[4]=min;f[5]=sum[S-2];f[6]=fminf(sum[0],sum[S-1]);f[7]=sqrtf(var);
    return 0;
}
int kws_wv_logit(const float *features,const unsigned *cols,size_t n,const float *mu,const float *sd,
                 const float *hw,const float *hb,size_t hidden,const float *ow,float ob,float *out)
{
    if(!features||!cols||!mu||!sd||!ow||!out||!n||n>8||hidden>16||(hidden&&(!hw||!hb))||!isfinite(ob))return -1;
    float a[8];for(size_t i=0;i<n;i++){if(cols[i]>=8||!isfinite(features[cols[i]])||!isfinite(mu[i])||!isfinite(sd[i])||sd[i]<=0)return -1;a[i]=(features[cols[i]]-mu[i])/sd[i];}
    float v=ob;
    if(hidden){for(size_t j=0;j<hidden;j++){float h=hb[j];for(size_t i=0;i<n;i++)h+=a[i]*hw[i*hidden+j];v+=tanhf(h)*ow[j];}}
    else for(size_t i=0;i<n;i++)v+=a[i]*ow[i];
    if(!isfinite(v))return -1;
    *out=v;return 0;
}
