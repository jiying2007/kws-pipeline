#include <stddef.h>
#include <math.h>
/* Exact stochastic CTC state audit, double precision, one sequence. */
int ctc_mass(const double *p,int t,int v,const int *q,int k,int blank,double *out) {
  if(k<1||k>32||v<2||v>64||blank<0||blank>=v||t<1)return -1;
  int sym[64],rev[64],m=0,qq[32],tr[32][64];
  for(int c=0;c<v;c++)rev[c]=-1;
  for(int j=0;j<k;j++){int c=q[j];if(c<0||c>=v||c==blank)return -2;if(rev[c]<0){rev[c]=m;sym[m++]=c;}qq[j]=rev[c];}
  int b=m,o=m+1,w=m+2,ext[65];
  for(int j=0;j<2*k+1;j++)ext[j]=(j%2)?qq[j/2]:b;
  for(int j=0;j<k;j++)for(int c=0;c<w;c++){
    tr[j][c]=0;
    if(c>=m)continue;
    for(int l=j+1;l>0;l--){int ok=1;for(int u=0;u<l;u++){int z=j+1-l+u;int x=z==j?c:qq[z];if(x!=qq[u]){ok=0;break;}}
      if(ok){tr[j][c]=l;break;}
    }
  }
  double a[32][64]={0},n[32][64],e[65]={0},f[65],r[64],success=0,empty=1;
  a[0][b]=1;e[0]=1;
  for(int i=0;i<t;i++){
    const double *row=p+(size_t)i*v;double sum=0;
    for(int c=0;c<m;c++)r[c]=row[sym[c]];
    r[b]=row[blank];for(int c=0;c<v;c++)if(c!=blank&&rev[c]<0)sum+=row[c];r[o]=sum;
    empty*=r[b];
    for(int j=0;j<k;j++)for(int c=0;c<w;c++)n[j][c]=0;
    for(int j=0;j<k;j++){
      double tot=0;for(int c=0;c<w;c++)tot+=a[j][c];n[j][b]+=tot*r[b];
      for(int c=0;c<w;c++)if(c!=b){
        n[j][c]+=a[j][c]*r[c];double z=fmax(0,tot-a[j][c])*r[c];int d=tr[j][c];
        if(d==k)success+=z;else n[d][c]+=z;
      }
    }
    for(int j=0;j<k;j++)for(int c=0;c<w;c++)a[j][c]=n[j][c];
    for(int j=0;j<2*k+1;j++){
      double z=e[j]+(j?e[j-1]:0);
      if(j>=2&&ext[j]!=b&&ext[j]!=ext[j-2])z+=e[j-2];
      f[j]=z*r[ext[j]];
    }
    for(int j=0;j<2*k+1;j++)e[j]=f[j];
  }
  double residual=0;for(int j=0;j<k;j++)for(int c=0;c<w;c++)residual+=a[j][c];
  if(fabs(residual+success-1)>1e-5)return -3;
  out[0]=e[2*k-1]+e[2*k];out[1]=success;out[2]=empty;return 0;
}
