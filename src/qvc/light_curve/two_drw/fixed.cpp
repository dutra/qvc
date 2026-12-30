// QVC two independent DRWs. State order X, D, E2(X), E12(X), Eblr(X).
// X,D have unit variance and independent Wiener increments. Disk and line
// transfer functions are causal and unit integral.
#include <algorithm>
#include <cmath>
#include <vector>
namespace {
using std::exp;

constexpr double Gap=.75, Frac=.55, Rate=9., Disk=2.;
constexpr int N=5,NA=2;
struct Mat{double a[N][N];};
struct Vec{double v[N];};
inline double dot(const Vec &x,const Vec &y){double z=0;for(int j=0;j<N;j++)z+=x.v[j]*y.v[j];return z;}
inline Vec mv(const Mat &A,const Vec &x){Vec y={};for(int i=0;i<N;i++)for(int j=0;j<N;j++)y.v[i]+=A.a[i][j]*x.v[j];return y;}
inline Mat tr(const Mat &A){Mat B;for(int i=0;i<N;i++)for(int j=0;j<N;j++)B.a[i][j]=A.a[j][i];return B;}
inline Mat mm(const Mat &A,const Mat &B){Mat C={};for(int i=0;i<N;i++)for(int k=0;k<N;k++)for(int j=0;j<N;j++)C.a[i][j]+=A.a[i][k]*B.a[k][j];return C;}
inline Mat minus(Mat A,const Mat &B){for(int i=0;i<N;i++)for(int j=0;j<N;j++)A.a[i][j]-=B.a[i][j];return A;}
inline double conv(double t,double ell,double et,double el,double h,double u){
 const double z=u-h;
 if(std::abs(z)<1.e-3)return u*el*(1+z*(.5+z*(1./6+z*(1./24+z*(1./120+z/720)))));
 return t/(t-ell)*(et-el);
}
inline double conv_dlogt(double t,double ell,double et,double el,double h,double u,double b){
 const double z=u-h;
 if(std::abs(z)<1.e-3)return u*el*h*(.5+z*(1./3+z*(1./8+z*(1./30+z/144.))));
 return (t*h*et-ell*b)/(t-ell);
}

struct System{
 double t[N], fast, slow, blr, norm, trueT, variance;
 Mat P={};
 System(double T,double ell){
  const double a=std::sqrt(1.-Frac), b=std::sqrt(Frac);
  const double dc=1.+(Rate-1.)*Frac;
  const double tf=T/dc;
  t[0]=tf; t[1]=Rate*tf; t[2]=2.; t[3]=12.; t[4]=ell;
  P.a[0][0]=P.a[1][1]=1.;
  for(int j=NA;j<N;j++)P.a[0][j]=P.a[j][0]=tf/(tf+t[j]);
  for(int j=NA;j<N;j++)for(int k=NA;k<N;k++)
   P.a[j][k]=(t[j]*P.a[0][j]+t[k]*P.a[0][k])/(t[j]+t[k]);
  // Only one rms convention for the continuum, at 2500 Angstrom.
  Vec ref=weights(0.,a,b,0.);
  variance=dot(ref,mv(P,ref));norm=1./std::sqrt(variance);
  fast=a*norm;slow=b*norm;trueT=tf*dc/variance;
  blr=1./std::sqrt(P.a[4][4]);
 }
 Vec weights(double L,double c,double h,double line) const{
  double d=Disk*exp(L*4./3.);
  double r=std::max(0.,std::min(1.,(d-2.)/10.)),p=std::max(0.,1.-d*.5);
  return Vec{{c*p,h,c*(1.-r-p),c*r,line}};
 }
 Vec head(double L,double v,double f)const{
  return weights(L,v*fast*exp(-Gap*Frac*L),v*slow*exp(Gap*(1.-Frac)*L),f*blr);
 }
 Mat trans(double d)const{
  Mat A={};
  for(int i=0;i<N;i++)A.a[i][i]=exp(-d/t[i]);
  for(int j=NA;j<N;j++)for(int i=0;i<1;i++)
    A.a[j][i]=conv(t[i],t[j],A.a[i][i],A.a[j][j],d/t[i],d/t[j]);
  return A;
 }
};
struct Step {Mat A,C,T;Vec H,q;double d;};
constexpr int K=40;
template<bool Grad>
double objective(int n,int k,const double *x,double ell,const double *dt,const double *H,const double *F,const double *L,const double *V,const double *J,const int *sv,const double *Z,double *dx){
 if(k<1||k>=K||ell<=0.)return NAN;
 double sigma=exp(x[0]);
 System y(exp(x[1]),ell);
 const double jj[3]={exp(2*x[3]),exp(2*x[4]),exp(2*x[5])};

 double B[K*K]={},chol[K*K]={},D[K*K]={},m[K]={};
 const int k1=k;
 Mat S={};

 double M[N][K]={};
 std::vector<Step> steps(Grad?n:0);
 std::vector<double> states(Grad?(1+N)*n*k:0);
 double ld=0.;
 for(int i=0;i<n;i++){
  if(sv[i]<0 || sv[i]>2) return NAN;
  double v=sigma*H[i]*exp(L[i]*x[2]);
  Vec h=y.head(L[i],v,sigma*F[i]);
  Mat C=minus(y.P,S);
  Vec q=mv(C,h);
  double d=V[i]+J[i]*jj[sv[i]]+dot(h,q);
  if(!(d>0))return NAN;
  double id=1/d;ld+=std::log(d);
  Mat A=y.trans(dt[i]);
  double E[K];
  for(int l=0;l<k;l++){E[l]=Z[i*k+l];for(int a=0;a<N;a++)E[l]-=h.v[a]*M[a][l];}
  for(int l=0;l<k1;l++){
   double r=E[l]*id;
   for(int t=0;t<=l;t++)B[l*k1+t]+=r*E[t];
  }
  if constexpr(Grad){
   auto buf=states.data()+(1+N)*i*k;
   std::copy_n(E,k,buf);
   for(int a=0;a<N;a++)std::copy_n(M[a],k,buf+(1+a)*k);
  }
  for(int l=0;l<k1;l++){
   double z=E[l]*id;
   double p[N];
   for(int i=0;i<N;i++)p[i]=M[i][l]+q.v[i]*z;
   for(int i=0;i<NA;i++)M[i][l]=A.a[i][i]*p[i];
   for(int i=NA;i<N;i++){M[i][l]=A.a[i][i]*p[i]+A.a[i][0]*p[0];}
  }
  for(int a=0;a<N;a++)for(int b=0;b<N;b++)S.a[a][b]+=q.v[a]*q.v[b]*id;
  if constexpr(Grad) steps[i]=Step{A,C,S,h,q,d};
  S=mm(mm(A,S),tr(A));
 }
 // Marginalize linear nuisance coefficients under their independent normal priors.
 for(int l=1;l<k;l++)for(int t=1;t<=l;t++){
  double z=B[l*k1+t]+(l==t?1:0);
  for(int j=1;j<t;j++)z-=chol[l*k+j]*chol[t*k+j];
  if(t==l){if(!(z>0))return NAN;ld+=std::log(z);chol[l*k+t]=std::sqrt(z);}
  else chol[l*k+t]=z/chol[t*k+t];
 }
 m[0]=1.;
 for(int t=0;t<(Grad?k:1);t++){
  double *out=t?D+t*k:m;
  for(int l=1;l<k;l++){
   double z=t?double(t==l):-B[l*k1];
   for(int j=1;j<l;j++)z-=chol[l*k+j]*out[j];
   out[l]=z/chol[l*k+l];
  }
  for(int l=k-1;l>0;l--){
   double z=out[l];
   for(int j=l+1;j<k;j++)z-=chol[j*k+l]*out[j];
   out[l]=z/chol[l*k+l];
  }
 }
 double quad=B[0];
 for(int l=1;l<k;l++)quad+=B[l*k1]*m[l];
 if constexpr(Grad){
  for(int l=0;l<k;l++){
   for(int t=0;t<k;t++)D[l*k+t]+=m[l]*m[t];
  }
  std::fill_n(dx,6,0.);
  double dM[N][K]={},dlt[N]={},dlnorm=0.,dlblr=0.;Mat dS={},dP={};
  for(int i=n-1;i>=0;i--){
   const auto &r=steps[i];const auto A=r.A;auto h=r.H;auto q=r.q;double id=1/r.d;
   auto E=states.data()+(1+N)*k*i;
   Vec dq={},dh={};
   auto dA=mm(mm(dS,A),r.T);
   for(int a=0;a<N;a++)for(int b=0;b<N;b++)dA.a[a][b]*=2.;
   auto dT=mm(mm(tr(A),dS),A);Vec bq=mv(dT,q);
   double dd=.5*id-dot(q,bq)*id*id;
   for(int a=0;a<N;a++)dq.v[a]=2.*id*bq.v[a];
   for(int l=0;l<k;l++){
    double de=0.;
    for(int t=0;t<k;t++)de+=D[l*k+t]*E[t];
    de*=id;dd-=.5*de*E[l]*id;
    Vec du={};
    for(int b=0;b<N;b++){
     double m0=E[k*(b+1)+l],u=m0+q.v[b]*id*E[l];
     for(int a=0;a<N;a++){
      dA.a[a][b]+=dM[a][l]*u;du.v[b]+=A.a[a][b]*dM[a][l];
     }
     dq.v[b]+=id*E[l]*du.v[b];
    }
    double df=dot(q,du)*id;
    dd-=df*E[l]*id;de+=df;
    for(int a=0;a<N;a++){
     dh.v[a]-=E[k*(a+1)+l]*de;dM[a][l]=du.v[a]-h.v[a]*de;
    }
   }
   for(int a=0;a<N;a++){dh.v[a]+=dd*q.v[a];dq.v[a]+=dd*h.v[a];}
   auto u=mv(r.C,dq);
   for(int a=0;a<N;a++){
    dh.v[a]+=u.v[a];
    for(int b=0;b<N;b++){
     double z=.5*(dq.v[a]*h.v[b]+dq.v[b]*h.v[a]);
     dP.a[a][b]+=z;dS.a[a][b]=dT.a[a][b]-z;
    }
   }
   double hl=dh.v[4]*h.v[4],hc=dot(dh,h)-hl;
   dlnorm+=hc;dlblr+=hl;
   dx[0]+=hc+hl;dx[2]+=hc*L[i];dx[3+sv[i]]+=2*dd*J[i]*jj[sv[i]];
   for(int j=0;j<N;j++)dlt[j]+=dA.a[j][j]*dt[i]/y.t[j]*A.a[j][j];
   for(int j=NA;j<N;j++)for(int l=0;l<1;l++){
    double h=dt[i]/y.t[l],u=dt[i]/y.t[j],e=A.a[l][l],b=A.a[j][l];
    double dc=conv_dlogt(y.t[l],y.t[j],e,A.a[j][j],h,u,b);
    dlt[l]+=dA.a[j][l]*dc;dlt[j]+=dA.a[j][l]*(u*(b-e)-dc);
   }
  }
  // Differentiate the small stationary algebra once, outside the scan.
  // All per-visit adjoints are analytic.
  {
   constexpr double eps=5.e-6;
   auto shifted=[&](double h){return System(exp(x[1]+h),ell);};
   System a=shifted(eps),b=shifted(-eps);
   double val=dlnorm*(a.norm-b.norm)/y.norm+dlblr*(a.blr-b.blr)/y.blr;
   for(int i=0;i<N;i++){
    val+=dlt[i]*(a.t[i]-b.t[i])/y.t[i];
    for(int l=0;l<N;l++)val+=dP.a[i][l]*(a.P.a[i][l]-b.P.a[i][l]);
   }
   dx[1]=val/(2.*eps);
  }

 }
 return .5*(ld+quad+n*1.83787706640934548356);
}
}
extern "C" double echo_ad(int n,int k,const double *x,double ell,const double *dt,const double *H,const double *F,const double *L,const double *V,const double *J,const int *sv,const double *Z,double *dx){
 return objective<true>(n,k,x,ell,dt,H,F,L,V,J,sv,Z,dx);
}
extern "C" void loglike(int m,int n,int k,const double *X,double ell,const double *dt,const double *H,const double *F,const double *L,const double *V,const double *J,const int *sv,const double *Z,double *out){
 for(int i=0;i<m;i++)out[i]=objective<false>(n,k,X+i*6,ell,dt,H,F,L,V,J,sv,Z,nullptr);
}

// Project only the variable flux. The caller adds the same noise, calibration
// covariance and target-only imaging mixture as in the full likelihood.
extern "C" int project_lc(int n,int k,const double* rows,const double* bands,
                         int count,const double*x,double*out) {
 if (k!=4) return 1;
 for(int a=0;a<count;++a,x+=6,out+=16) {
  System y(exp(x[1]),68.);
  Vec G[4]={},H[4]={};
  for(int b=0;b<4;b++){
   const double *u=bands+b*3;
   H[b]=y.head(u[0],exp(x[0]+x[2]*u[0])*u[1],exp(x[0])*u[2]);
  }
  std::fill_n(out,16,0.);
  for(int i=0;i<n;i++){
   const double *r=rows+6*i;
   const auto h=H[int(r[1])],p=mv(y.P,h);
   const auto A=y.trans(r[0]);
   double v[4];
   for(int j=0;j<4;j++) v[j]=dot(G[j],h)+.5*r[j+2]*dot(h,p);
   for(int j=0;j<4;j++){
    double w=r[j+2];
    for(int l=0;l<4;l++){
     out[j*4+l]+=w*v[l];
     out[l*4+j]+=w*v[l];
    }
    for(int l=0;l<N;l++) G[j].v[l]+=w*p.v[l];
    G[j]=mv(A,G[j]);
   }
  }
 }
 return 0;
}
