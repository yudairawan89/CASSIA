#include <math.h>
#include <stdint.h>
// Terminal decisions, then the strict, open and optionally priced passes.
double plan(int n, const double *dev,const uint8_t *safe,const double *mass,const double *charge,
 const int32_t *start,const int32_t *edges,const double *F,int balance,double price,int8_t *out) {
 double best[n],cert[n],v[n],roots[3]; int8_t a[n],b[n];
 for(int i=0;i<n;i++){
  best[i]=cert[i]=-INFINITY;a[i]=b[i]=0;
  for(int j=0;j<45;j++){
   double x=dev[i*45+j]+F[j];
   if(x>best[i]){best[i]=x;a[i]=j;}
   if(safe[i*45+j] && x>cert[i]){cert[i]=x;b[i]=j;}
  }
 }
 for(int t=0;t<(balance==1?3:2);t++){
  double lambda=t==0?INFINITY:t==1?0:price;
  int save=(t==0 && balance==0)||(t==1 && balance>1)||t==2;
  for(int i=0;i<n;i++){
   double z=best[i]-lambda;
   int8_t act=z>cert[i]?a[i]:b[i];
   double stop=((z>cert[i]?z:cert[i])-charge[i])*mass[i],high=-INFINITY;
   int8_t q=0;
   for(int j=start[i];j<start[i+1];j++){
    double tmp=v[edges[3*j]]+v[edges[3*j+1]];
    if(tmp>high){high=tmp;q=edges[3*j+2];}
   }
   if(save)out[i]=high>stop+1e-15?q:act;
   v[i]=high>stop?high:stop;
  }
  roots[t]=v[n-1];
 }
 return roots[1]>roots[0]?roots[1]-roots[0]:0;
}
