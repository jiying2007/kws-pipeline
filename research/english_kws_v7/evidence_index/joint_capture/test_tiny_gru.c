#include "tiny_gru.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#define I KWS_GRU_INPUT
#define H KWS_GRU_HIDDEN
static float wi[3*H*I],wh[3*H*H],bi[3*H],bh[3*H],wo[3*H],bo[3];
static float x[5*I],y[5*3],z[5*3],a[H],b[H];
int main(void){
 /* Zero all weights: zero hidden -> direction 0, sigmoid mask .5. */
 if(kws_gru_run(wi,wh,bi,bh,wo,bo,x,5,3,0,a,y))return 1;
 for(size_t j=0;j<15;j++)if(y[j]!=.5f)return 2;
 /* Bias-driven independent GRU unit: r=z=.5, n=tanh(.6+.5*.4). */
 bi[2*H]=.6f;bh[2*H]=.4f;wo[0]=1.f;bo[2]=.25f;
 memset(a,0,sizeof a);memset(b,0,sizeof b);
 if(kws_gru_run(wi,wh,bi,bh,wo,bo,x,5,3,1,a,y))return 3;
 float n=tanhf(.8f),v=0.f;
 for(size_t j=0;j<5;j++){v=.5f*n+.5f*v;if(fabsf(y[j*3]-2.25f*tanhf(v))>1e-6f||y[j*3+1]!=0.f||y[j*3+2]!=.25f)return 4;}
 if(kws_gru_run(wi,wh,bi,bh,wo,bo,x,2,3,1,b,z)||kws_gru_run(wi,wh,bi,bh,wo,bo,x+2*I,3,3,1,b,z+6))return 5;
 if(memcmp(y,z,sizeof y)||memcmp(a,b,sizeof a))return 6;
 if(kws_gru_run(wi,wh,bi,bh,wo,bo,x,5,2,1,a,y)!=-1)return 7;
 puts("tiny GRU deterministic zero, gate, chunk state, invalid-dimension checks passed");return 0;
}
