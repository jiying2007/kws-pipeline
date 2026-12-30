/* Research-only noise-prefix frozen 9-tap differential ANC. 
 * Output at time t uses mean[t-4] and difference[t..t-8].
 * fit uses only samples before prefix_end; coefficients never update in apply.
 */
#include <stdint.h>
#include <stddef.h>
#include <math.h>
#include <string.h>
#define N 9
static double diff(const int16_t*x,size_t t){return ((double)x[2*t]-(double)x[2*t+1])/65536.;}
static double mean(const int16_t*x,size_t t){return ((double)x[2*t]+(double)x[2*t+1])/65536.;}
int anc_fit(const int16_t*x,size_t prefix_end,double*w){
 double a[N][N+1]={{0}},trace=0;
 if(!x||!w||prefix_end<2*N||prefix_end>SIZE_MAX/2)return -1;
 for(size_t t=N-1;t<prefix_end;t++){
  double d[N],y=mean(x,t-4);
  for(int j=0;j<N;j++)d[j]=diff(x,t-j);
  for(int j=0;j<N;j++){for(int k=0;k<N;k++)a[j][k]+=d[j]*d[k];a[j][N]+=d[j]*y;}
 }
 for(int j=0;j<N;j++)trace+=a[j][j];
 double ridge=0.02*trace/N+1e-6;
 for(int j=0;j<N;j++)a[j][j]+=ridge;
 for(int j=0;j<N;j++){
  int piv=j;for(int k=j+1;k<N;k++)if(fabs(a[k][j])>fabs(a[piv][j]))piv=k;
  if(piv!=j)for(int k=j;k<=N;k++){double d=a[j][k];a[j][k]=a[piv][k];a[piv][k]=d;}
  if(fabs(a[j][j])<1e-15)return -2;
  double d=a[j][j];for(int k=j;k<=N;k++)a[j][k]/=d;
  for(int i=0;i<N;i++)if(i!=j){double q=a[i][j];for(int k=j;k<=N;k++)a[i][k]-=q*a[j][k];}
 }
 double z=0;for(int j=0;j<N;j++){w[j]=a[j][N];z+=fabs(w[j]);}if(z>1.)for(int j=0;j<N;j++)w[j]/=z;
 return 0;
}
int anc_apply(const int16_t*x,size_t frames,const double*w,double strength,size_t active_from,int16_t*y){
 if(!x||!w||!y||!isfinite(strength)||strength<0||strength>1||frames>SIZE_MAX/2||active_from>frames)return -1;
 double l1=0;for(int j=0;j<N;j++){if(!isfinite(w[j]))return -1;l1+=fabs(w[j]);}if(l1>1.+1e-12)return -1;
 for(size_t t=0;t<frames;t++){
  double v=t<4?0:mean(x,t-4);
  if(t>=8&&t>=active_from)for(int j=0;j<N;j++)v-=strength*w[j]*diff(x,t-j);
  v=nearbyint(v*32768.);if(v>32767)v=32767;if(v< -32768)v=-32768;
  y[t]=(int16_t)v;
 }
 return 0;
}
