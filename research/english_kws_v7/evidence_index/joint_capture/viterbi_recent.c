#include "viterbi_recent.h"
#include <math.h>
#include <limits.h>
#define MAXT 160
#define MAXM 32
#define MAXS (2*MAXM)
int kws_viterbi_recent(const float *lp,size_t T,size_t C,const uint16_t *q,size_t M,size_t R,double *score,int16_t *first,int16_t *last){
 if(!lp||!q||!score||!first||!last||T==0||T>MAXT||C<2||C>256||M==0||M>MAXM||R==0)return -1;
 for(size_t k=0;k<M;k++){if(q[k]==0||q[k]>=C)return -1;first[k]=-1;last[k]=-1;}
 const size_t S=2*M; double prev[MAXS],cur[MAXS];int8_t bp[MAXT][MAXS];double best=-INFINITY;int bt=-1,bp0=-1;
 for(size_t s=0;s<S;s++)prev[s]=-INFINITY;
 prev[0]=0.;
 for(size_t t=0;t<T;t++){
  cur[0]=0.;bp[t][0]=0;
  for(size_t c=0;c<C;c++)if(!isfinite(lp[t*C+c]))return -1;
  for(size_t s=1;s<S;s++){
   int p=(int)s;double v=prev[s];unsigned token=s%2?q[s/2]:0;
   double entry=prev[s-1];int ep=(int)s-1;
   if(s%2&&s>=3&&q[s/2]!=q[s/2-1]&&prev[s-2]>entry){entry=prev[s-2];ep=(int)s-2;}
   if(entry>v){v=entry;p=ep;}
   cur[s]=v+lp[t*C+token];bp[t][s]=(int8_t)p;
   if(s==S-1&&t+(R<T?R:T)>=T&&entry+lp[t*C+token]>best){best=entry+lp[t*C+token];bt=(int)t;bp0=ep;}
  }
  for(size_t s=0;s<S;s++)prev[s]=cur[s];
 }
 if(bt<0||!isfinite(best)){*score=-INFINITY;return 1;}
 int s=(int)S-1,t=bt,first_step=1;
 while(s>0&&t>=0){
  if(s%2){int k=s/2;if(last[k]<0)last[k]=(int16_t)t;first[k]=(int16_t)t;}
  s=first_step?bp0:bp[t][s];first_step=0;t--;
 }
 for(size_t k=0;k<M;k++)if(first[k]<0||last[k]<first[k])return -1;
 *score=best;return 0;
}
