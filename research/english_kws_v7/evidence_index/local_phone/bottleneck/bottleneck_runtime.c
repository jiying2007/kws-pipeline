#include "bottleneck_runtime.h"
#include <string.h>
#include <math.h>
#include <limits.h>
#define BN_NEG (-10000.)
int bn_init(bn_state *s,unsigned count,const unsigned *lengths,const unsigned *query){
    if (!s||!lengths||!query||count==0||count>BN_MAX_BANK)return -1;
    memset(s,0,sizeof(*s));
    for(unsigned k=0;k<count;k++){
        unsigned u=lengths[k];if(!u||u>BN_MAX_QUERY)return -1;s->len[k]=u;
        for(unsigned j=0;j<u;j++){
            unsigned p=query[k*BN_MAX_QUERY+j];if(p>=BN_PHONES)return -1;s->query[k][j]=p;
            for(unsigned a=0;a<BN_RING;a++)s->dp[k][j][a]=BN_NEG;
        }
    }s->count=count;return 0;
}
int bn_step(bn_state *s,const double *e,double *score){
    if(!s||!e||!score||s->count==0||s->count>BN_MAX_BANK||s->frames==UINT64_MAX)return -1;
    for(unsigned p=0;p<BN_PHONES;p++)if(!isfinite(e[p])||fabs(e[p])>1000.)return -1;
    uint64_t t=s->frames+1;unsigned idx=t%BN_RING,prev=(t-1)%BN_RING;
    for(unsigned p=0;p<BN_PHONES;p++)s->prefix[idx][p]=s->prefix[prev][p]+e[p];
    double seg[BN_PHONES][BN_MAX_D+1];unsigned mx=t<BN_MAX_D?(unsigned)t:BN_MAX_D;
    for(unsigned p=0;p<BN_PHONES;p++)for(unsigned d=BN_MIN_D;d<=mx;d++)seg[p][d]=(s->prefix[idx][p]-s->prefix[(t-d)%BN_RING][p])/d;
    for(unsigned k=0;k<s->count;k++){
        for(unsigned j=0;j<s->len[k];j++){
            double best=BN_NEG;unsigned p=s->query[k][j];
            for(unsigned d=BN_MIN_D;d<=mx;d++){
                double a=seg[p][d];
                if(j){double b=s->dp[k][j-1][(t-d)%BN_RING];a=a<b?a:b;}
                if(a>best)best=a;
            }s->dp[k][j][idx]=best;
        }score[k]=s->dp[k][s->len[k]-1][idx];
    }s->frames=t;return 0;
}
unsigned bn_state_bytes(void){return sizeof(bn_state);}

int bn_run(bn_state *s,const double *e,unsigned frames,double *out){
    if(!s||!e||!out)return -1;
    for(unsigned i=0;i<frames;i++)if(bn_step(s,e+(size_t)i*BN_PHONES,out+(size_t)i*s->count))return -1;
    return 0;
}
