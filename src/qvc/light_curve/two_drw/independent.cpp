// Two independently driven damped random walks, disk response, six delayed
// emissions, static Gaussian nuisance coefficients. Dense P is stationary.
// The filter carries S=P-C rather than C. S evolves as A S A^T without Q.
// Returning unconstrained derivatives makes physical priors a caller decision.
#include <cmath>
#include <vector>
#include <algorithm>
#include <limits>
namespace {
// Each selected line j maps its fitted rest-frame centroid l_j to two
// time constants r*l_j and (1-r)*l_j. A signed linear combination of two
// parallel exponential responses is exactly their causal serial convolution.
// No extra random forcing and no explicit lag grid.
// Mg II, C IV, C III], remaining broad lines and Fe II have two stages.
// The Balmer continuum has one. Never change this through a build flag.
constexpr unsigned mask=31;
constexpr double frac=.65;
static_assert(mask < 64 && frac > 0.5 && frac < 1.0, "shape");
constexpr int popn(unsigned m){return m ? int(m&1U)+popn(m>>1U) : 0;}
constexpr int exf=12+popn(mask), slow_idx=exf+1, exs=slow_idx+1;
constexpr int ND=exs+1, NP=26, NB=4;
constexpr int pair_index(int j){return 12+popn(mask & ((1u<<j)-1));}
using std::exp;
template<int N> struct Vec {
 double v[N];
 double& operator[](int i){return v[i];}
 const double& operator[](int i)const{return v[i];}
};
template<int N> struct Mat {
 Vec<N> a[N];
 Vec<N>& operator[](int i){return a[i];}
 const Vec<N>& operator[](int i)const{return a[i];}
};
template<int N> inline double dot(const Vec<N>&a,const Vec<N>&b) {
 double s=0.;for(int k=0;k<N;++k)s+=a[k]*b[k];return s;
}
template<int N> inline Vec<N> mv(const Mat<N>&m,const Vec<N>&a) {
 Vec<N> b;for(int k=0;k<N;k++)b[k]=dot(m[k],a);return b;
}
struct Model{
 Vec<ND> tau{},fast{},slow{},band[NB]{};
 Mat<ND> P{};
 double jit[3],scale[NB];
 Model(const double *x,const double *a) {
  for(int j=0;j<NB;j++)scale[j]=exp(x[20+j]);
  double f=1./(1.+exp(-x[15])),ratio=1.+exp(x[16]),gap=x[25],d=exp(x[24]),ex=4./3.;
  tau[0]=exp(x[1])/(1.+f*(ratio-1.));tau[1]=ratio*tau[0];
  for(int b=0;b<4;++b){tau[b+2]=d*exp(ex*a[b*10]);fast[b+2]=1.;}
  for(int j=6;j<slow_idx;j++)fast[j]=1.;
  tau[slow_idx]=d;
  slow[slow_idx]=1.;
  tau[exf]=tau[exs]=exp(a[9]);slow[exs]=1.;
  for(int j=0;j<6;j++){
   double ell=exp(x[j+3]);
   tau[6+j]=ell;
   if(mask&(1u<<j)){
    tau[6+j]=frac*ell;
    tau[pair_index(j)]=(1.-frac)*ell;
   }
  }
  P[0][0]=P[1][1]=1.;
  for(int k=2;k<ND;k++){
   P[0][k]=P[k][0]=fast[k]*tau[0]/(tau[0]+tau[k]);
   P[1][k]=P[k][1]=slow[k]*tau[1]/(tau[1]+tau[k]);
  }
  for(int j=2;j<ND;j++)for(int k=2;k<ND;k++)
   P[j][k]=(tau[k]*(fast[j]*P[0][k]+slow[j]*P[1][k])+
            tau[j]*(fast[k]*P[0][j]+slow[k]*P[1][j]))/(tau[k]+tau[j]);
  // Unit area does not preserve variance. Keep 2500 A fractional RMS fixed.
  double norm=1./std::sqrt(f*tau[1]/(tau[1]+d)+(1.-f)*tau[0]/(tau[0]+d));
  const double drive_rms=std::sqrt(1.-f)*norm;
  for(int b=0;b<NB;b++){
   const double*u=a+b*10;
   double lam=u[0],h=exp(x[0]+x[2]*lam)*u[1]*norm;
   band[b][2+b]=h*std::sqrt(1.-f)*exp(-gap*f*lam);
   band[b][slow_idx]=h*std::sqrt(f)*exp(gap*(1.-f)*lam);
   {double he=exp(x[0]+x[2]*lam)*u[8]*norm;
   band[b][exf]=he*std::sqrt(1.-f)*exp(-gap*f*lam);
   band[b][exs]=he*std::sqrt(f)*exp(gap*(1.-f)*lam);}
   for(int j=0;j<6;j++){
    double amp=u[j+2]*exp(x[0]+x[9+j])*drive_rms;
    if(mask&(1u<<j)){
     amp/=(2.*frac-1.);
     band[b][6+j]=frac*amp;
     band[b][pair_index(j)]=-(1.-frac)*amp;
    }else band[b][6+j]=amp;
   }
   for(int j=0;j<ND;j++)band[b][j]*=scale[b];
  }
  for(int i=0;i<3;i++)jit[i]=exp(2*x[17+i]);
 }
};
inline double drive(double t,double T,double h,double E,double e) {
 double u=h/t,w=u-h/T;
 if(std::abs(w)<.001)return u*e*(1+w*(.5+w*(1./6.+w*(1./24.+w/120.))));
 return T/(T-t)*(E-e);
}
inline void derive(double t,double T,double h,double E,double e,double w,double v,
                   double b,double &base,double &lag){
 double u=h/t,r=h/T,z=u-r;
 double d=std::abs(z)<.001?w*u*e*r*(.5+z*(1./3.+z*(1./8.+z*(1./30.+z/144.)))):(w*T*r*E-t*b)/(T-t);
 base+=d*v;
 lag+=(u*(b-w*E)-d)*v;
}
template<int N> struct Step{
 Mat<N> S;
 Vec<N> m,q,e,b,c;
 double d,r;
};
template<int N,bool Grad,bool Sim> double run(int n,int k,const double*obs,const double*args,
                                               const double*x,double*out,Step<N>*mem) {
 Model model(x,args);
 Vec<N> m{},E{},B{},C{},h{};
 Mat<N> S{};
 Vec<ND> offsets[NB];
 for(int b=0;b<NB;b++)offsets[b]=mv(model.P,model.band[b]);
 double ll=0.;
 for(int j=ND;j<N;j++)E[j]=1.;
 for(int i=0;i<n;i++){
  const double *row=obs+(k+6)*i;const int band=int(row[1]);
  std::copy_n(model.band[band].v,ND,h.v);std::copy_n(row+6,k,h.v+ND);
  Vec<N> q;
  for(int j=0;j<ND;j++)q[j]=offsets[band][j]-dot(S[j],h);
  for(int j=ND;j<N;j++)q[j]=h[j]-dot(S[j],h);
  double d=row[2]+row[4]*model.jit[int(row[5])]+dot(q,h);
  if(!(d>0.)||!std::isfinite(d))return 1.e100;
  double r;
  if constexpr(Sim){r=row[3]*std::sqrt(d);out[i]=r+dot(h,m)+(model.scale[band]-1.);}
  else r=row[3]-dot(h,m)-(model.scale[band]-1.);
  double v=1./d,rv=r*v;
  ll+=std::log(d)+r*rv+1.83787706640934548;
  for(int j=0;j<ND;j++)E[j]=exp(-row[0]/model.tau[j]);
  for(int j=2;j<ND;j++){
   B[j]=model.fast[j]*drive(model.tau[j],model.tau[0],row[0],E[0],E[j]);
   if(j>=slow_idx)C[j]=model.slow[j]*drive(model.tau[j],model.tau[1],row[0],E[1],E[j]);
  }
  if constexpr(Grad){auto&r0=mem[i];r0.q=q;r0.r=r;r0.d=d;r0.e=E;r0.b=B;r0.c=C;}
  for(int j=0;j<N;j++){
   m[j]+=rv*q[j];
   for(int l=0;l<N;l++)S[j][l]+=q[j]*v*q[l];
  }
  if constexpr(Grad){mem[i].S=S;mem[i].m=m;}
  // Simultaneous observations still update the filter. Their time
  // transition is the identity, so it contributes no time derivative.
  if(row[0]==0.)continue;
  const Vec<N> U=S[0],V=S[1];
  const double m0=m[0],m1=m[1];
  for(int j=0;j<N;j++){
   m[j]=E[j]*m[j]+B[j]*m0+C[j]*m1;
   double u=E[j]*U[j]+B[j]*U[0]+C[j]*U[1];
   double v2=E[j]*V[j]+B[j]*V[0]+C[j]*V[1];
   for(int l=0;l<(j<ND?N:ND);l++)
    S[j][l]=(E[j]*S[j][l]+B[j]*U[l]+C[j]*V[l])*E[l]+u*B[l]+v2*C[l];
  }
 }
 // A visit marginal needs only the saved innovations, without the reverse sweep.
 if constexpr(Grad) {
  if(!out)return .5*ll;
 }
 if constexpr(Grad){
  Mat<N> G{};Vec<N> g{};
  Mat<ND> dP{};Vec<ND> dH[4]{},dt{};
  for(int j=0;j<NP;j++)out[j]=0.;
  for(int i=n-1;i>=0;i--){
   const auto&w=mem[i];const auto&e=w.e;const auto&b=w.b;const auto&c=w.c;const auto&Z=w.S;
   const double*row=obs+(k+6)*i;int band=int(row[1]);
   std::copy_n(model.band[band].v,ND,h.v);std::copy_n(row+6,k,h.v+ND);
   if(row[0]!=0.){
    // Accumulate the transition derivative by column. Only the last
    // filtered state couples to the second independent driver. Preserve
    // summation order even when the floating-point covariance has skew.
    Vec<ND> de0,db0;
    double dc0=g[slow_idx]*w.m[1],dc1=g[exs]*w.m[1];
    for(int j=0;j<ND;j++){
     de0[j]=g[j]*w.m[j];
     db0[j]=g[j]*w.m[0];
    }
    for(int l=0;l<N;l++){
     double H0=e[l]*Z[l][0]+b[l]*Z[0][0]+c[l]*Z[1][0];
     double H1=e[l]*Z[l][1]+b[l]*Z[0][1]+c[l]*Z[1][1];
     dc0+=2.*G[slow_idx][l]*H1;dc1+=2.*G[exs][l]*H1;
     for(int j=0;j<ND;j++){
      double v=2.*G[j][l];
      de0[j]+=v*(e[l]*Z[l][j]+b[l]*Z[0][j]+c[l]*Z[1][j]);
      db0[j]+=v*H0;
     }
    }
    for(int j=0;j<ND;j++){
     double de=de0[j],db=db0[j],dc=(j==exs?dc1:dc0);
     dt[j]+=de*e[j]*row[0]/model.tau[j];
     if(j>=2){
      derive(model.tau[j],model.tau[0],row[0],e[0],e[j],model.fast[j],db,b[j],dt[0],dt[j]);
      if(j>=slow_idx)derive(model.tau[j],model.tau[1],row[0],e[1],e[j],model.slow[j],dc,c[j],dt[1],dt[j]);
     }
    }
    Vec<N> gb=mv(G,b),gc=mv(G,c);
    double g0=dot(g,b),g1=dot(g,c);
    for(int j=0;j<N;j++){
     g[j]*=e[j];for(int l=0;l<N;l++)G[j][l]*=e[j]*e[l];
    }
    g[0]+=g0;g[1]+=g1;
    for(int j=0;j<N;j++){
     G[j][0]+=e[j]*gb[j];G[0][j]+=e[j]*gb[j];
     G[j][1]+=e[j]*gc[j];G[1][j]+=e[j]*gc[j];
    }
    G[0][0]+=dot(b,gb);G[1][1]+=dot(c,gc);
    double cross=dot(b,gc);G[0][1]+=cross;G[1][0]+=cross;
   }
   Vec<N> gq=mv(G,w.q);
   double iv=1./w.d,riv=w.r*iv,v=dot(g,w.q);
   double dr=riv+v*iv,dd=.5*(iv-riv*riv)-v*riv*iv-dot(gq,w.q)*iv*iv;
   out[20+band]-=dr*model.scale[band];
   int sv=int(row[5]);out[17+sv]+=2.*model.jit[sv]*row[4]*dd;
   Vec<N> dq;Vec<ND>dqs;
   for(int j=0;j<N;j++){dq[j]=riv*g[j]+2.*iv*gq[j]+dd*h[j];if(j<ND)dqs[j]=dq[j];}
   auto common=iv*dot(w.q,dq);
   for(int j=0;j<ND;j++){
    dH[band][j]+=dd*w.q[j]-dr*(w.m[j]-riv*w.q[j])+dot(model.P[j],dqs)-dot(Z[j],dq)+w.q[j]*common;
    for(int l=0;l<ND;l++)dP[j][l]+=.5*(dq[j]*h[l]+dq[l]*h[j]);
   }
   for(int j=0;j<N;j++){
    g[j]-=dr*h[j];
    for(int l=0;l<N;l++)G[j][l]-=.5*(dq[j]*h[l]+dq[l]*h[j]);
   }
  }
  out[1]=dt[0]+dt[1];for(int j=0;j<6;j++){
   out[3+j]=dt[6+j];
   if(mask&(1u<<j))out[3+j]+=dt[pair_index(j)];
  }
  for(int b0=0;b0<NB;b0++)out[20+b0]+=dot(dH[b0],model.band[b0]);
  double par[NP];std::copy_n(x,NP,par);
  // Chain rule for the two ordered damping times at fixed pre-filter T.
  double f=1./(1.+exp(-x[15])),a1=exp(x[16]),t=f*a1/(1.+f*a1);
  out[15]=-t*(1.-f)*(dt[0]+dt[1]);
  out[16]=-t*(dt[0]+dt[1])+a1/(1.+a1)*dt[1];
  // Four filter times scale linearly with d. dt is the log-time gradient.
  out[24]=dt[2]+dt[3]+dt[4]+dt[5]+dt[slow_idx];
  for(int h0=0;h0<19;h0++){
   const int j=h0<17?h0:h0+7;
   const double step=1.e-5;
   par[j]=x[j]+step;Model hi(par,args);
   par[j]=x[j]-step;Model lo(par,args);par[j]=x[j];
   double a=0.;
   for(int l=0;l<NB;l++)a+=dot(dH[l],hi.band[l])-dot(dH[l],lo.band[l]);
   for(int k0=0;k0<ND;k0++)for(int l=0;l<ND;l++)a+=dP[k0][l]*(hi.P[k0][l]-lo.P[k0][l]);
   out[j]+=a/(2.*step);
  }
 }
 return .5*ll;
}
// SIMD-independent LC trials. One lower triangle per batch of proposals.
// The rank-one update and deterministic state transition are fused, using
// the post-measurement rows 0 and 1. No approximation to covariance or time.
#if defined(__AVX512F__)
constexpr int WN=8;
#elif defined(__AVX2__)
constexpr int WN=4;
#else
constexpr int WN=2;
#endif
typedef double Wide __attribute__((vector_size(WN*8)));
inline Wide all(double x) {Wide v{};for(int r=0;r<WN;r++)v[r]=x;return v;}
inline int at(int j,int l){return j*(j+1)/2+l;}
template<int N>
void widefilter(int n,int k,const double *obs,const double*args,const double*x,double*out) {
 Wide S[(N*(N+1))/2]{},m[N]{},h[N]{},q[N];
 Wide tau[ND],E[N]{},B[N]{},C[N]{},P[NB][ND],H[NB][ND],scale[NB],jit[3];
 for(int j=ND;j<N;j++)E[j]=all(1.);
 for(int r=0;r<WN;r++){
  Model f(x+r*NP,args);
  for(int b=0;b<NB;b++){
   scale[b][r]=f.scale[b];
   for(int j=0;j<ND;j++){
    H[b][j][r]=f.band[b][j];P[b][j][r]=dot(f.band[b],f.P[j]);
   }
  }
  for(int j=0;j<ND;j++)tau[j][r]=f.tau[j];
  for(int j=0;j<3;j++)jit[j][r]=f.jit[j];
 }
 double last=-1.;
 Wide sum{};

 for(int i=0;i<n;i++,obs+=k+6){
  int b=int(obs[1]),sv=int(obs[5]);
  Wide v=all(obs[2])+obs[4]*jit[sv],e=all(obs[3]+1.)-scale[b];
  for(int j=0;j<ND;j++){h[j]=H[b][j];q[j]=P[b][j];}
  for(int j=ND;j<k+ND;j++){q[j]=h[j]=all(obs[6+j-ND]);}
  for(int j=0;j<k+ND;j++){
   Wide s=q[j]-S[at(j,j)]*h[j];
   for(int l=0;l<j;l++){
    Wide t=S[at(j,l)];
    s-=t*h[l];q[l]-=t*h[j];
   }
   q[j]=s;
  }
  for(int j=0;j<k+ND;j++){v+=q[j]*h[j];e-=m[j]*h[j];}
  Wide iv=1./v,rv=e*iv;
  for(int r=0;r<WN;r++)sum[r]+=std::log(v[r]);
  sum+=e*rv;
  const double delta=obs[0];
  if(delta!=last){
   last=delta;
   if(delta==0.){
    for(int j=0;j<ND;j++){E[j]=all(1.);B[j]=C[j]=Wide{};}
   }else{
    for(int j=0;j<ND;j++)for(int r=0;r<WN;r++)E[j][r]=std::exp(-delta/tau[j][r]);
    for(int j=2;j<slow_idx;j++){
     Wide z=delta/tau[j]-delta/tau[0];
     Wide normal=(tau[0]/(tau[0]-tau[j]))*(E[0]-E[j]);
     Wide small=(delta/tau[j])*E[j]*(1.+z*(.5+z*(1./6.+z*(1./24.+z/120.))));
     B[j]=(((z<.001)&(z>-.001))?small:normal);
    }
    for(int s1=slow_idx;s1<ND;s1++)for(int r=0;r<WN;r++)C[s1][r]=drive(tau[s1][r],tau[1][r],delta,E[1][r],E[s1][r]);
   }
  }
  Wide U[N],V[N];
  for(int j=0;j<k+ND;j++){
   U[j]=S[at(j,0)]+q[0]*iv*q[j];
   if(j>0)V[j]=S[at(j,1)]+q[1]*iv*q[j];
  }
  V[0]=U[1];
  Wide m0=m[0]+rv*q[0],m1=m[1]+rv*q[1];
  for(int j=0;j<k+ND;j++){
   Wide qiv=q[j]*iv;
   if(j<ND){
    Wide u=E[j]*U[j]+B[j]*U[0]+C[j]*U[1];
    Wide w=E[j]*V[j]+B[j]*V[0]+C[j]*V[1];
    m[j]=E[j]*(m[j]+rv*q[j])+B[j]*m0+C[j]*m1;
    for(int l=0;l<=j;l++){
     Wide &cur=S[at(j,l)];
     cur=(E[j]*(cur+qiv*q[l])+B[j]*U[l]+C[j]*V[l])*E[l]+u*B[l]+w*C[l];
    }
   }else{
    m[j]+=rv*q[j];
    for(int l=0;l<ND;l++){
     Wide &cur=S[at(j,l)];cur=(cur+qiv*q[l])*E[l]+U[j]*B[l]+V[j]*C[l];
    }
    for(int l=ND;l<=j;l++)S[at(j,l)]+=qiv*q[l];
   }
  }
 }
 for(int r=0;r<WN;r++)out[r]=std::isfinite(sum[r])?.5*(sum[r]+n*1.83787706640934548):1.e100;
}

template<int N> void batch(int n,int k,const double* obs,const double* args,int count,const double*x,double*out,int mode){
 if(mode==1){
  // Each thread overwrites all n active records before the reverse sweep.
  static thread_local std::vector<Step<N>> steps;
  if(steps.size()<static_cast<std::size_t>(n))steps.resize(n);
  std::fill_n(out+1,NP,0.);
  out[0]=run<N,true,false>(n,k,obs,args,x,out+1,steps.data());
 } else if(mode==2)out[n]=run<N,false,true>(n,k,obs,args,x,out,nullptr);
 else {
  int j=0;
  for(;j+WN<=count;j+=WN)widefilter<N>(n,k,obs,args,x+j*NP,out+j);
  for(;j<count;j++)out[j]=run<N,false,false>(n,k,obs,args,x+NP*j,nullptr,nullptr);
 }
}
} // namespace
extern "C" void eval_full(int n,int k,const double* obs,const double* args,int count,const double*x,double*out,int mode){
 if(k==0)batch<ND+0>(n,k,obs,args,count,x,out,mode);
 else if(k<=4)batch<ND+4>(n,k,obs,args,count,x,out,mode);
 else if(k<=10)batch<ND+10>(n,k,obs,args,count,x,out,mode);
 else if(k<=16)batch<ND+16>(n,k,obs,args,count,x,out,mode);
 else if(k<=24)batch<ND+24>(n,k,obs,args,count,x,out,mode);
 else out[0]=std::numeric_limits<double>::quiet_NaN();
}


// Covariance of at most eight linear measurements of a stationary, filtered OU.
// Accumulate Cov(current states, all previously accumulated contrasts) instead
// of forming an epoch covariance. Weight rows have one or two nonzero entries.

namespace {
template<int L> void project(int n,const double*obs,const double*args,
                     int count,const double*x,double*out){
 for(int p=0;p<count;p++,x+=NP,out+=L*L){
  Model mod(x,args);
  Vec<ND> ph[NB];double var[NB];
  for(int b=0;b<NB;++b){
   ph[b]=mv(mod.P,mod.band[b]);var[b]=dot(ph[b],mod.band[b]);
  }
  // L short columns carry the current cross covariances.
  Vec<ND> H[L]{};
  double*U=out;
  std::fill_n(U,L*L,0.);
  const double *row=obs;
  for(int r=0;r<n;++r,row+=L+2){
   const double *w=row+2;
   const int b=int(row[1]);
   double V[L];for(int j=0;j<L;++j)V[j]=dot(mod.band[b],H[j])+.5*w[j]*var[b];
   for(int j=0;j<L;++j)if(w[j]!=0.){
    for(int l=0;l<L;++l){U[L*j+l]+=w[j]*V[l];U[L*l+j]+=w[j]*V[l];}
    for(int k=0;k<ND;++k)H[j][k]+=ph[b][k]*w[j];
   }
   // Simultaneous observations still update the filter. Their time
  // transition is the identity, so it contributes no time derivative.
  if(row[0]==0.)continue;
   Vec<ND> e,cf{},cs{};
   for(int k=0;k<ND;++k)e[k]=exp(-row[0]/mod.tau[k]);
   for(int k=2;k<ND;++k){
     cf[k]=mod.fast[k]*drive(mod.tau[k],mod.tau[0],row[0],e[0],e[k]);
     if(k>=slow_idx)cs[k]=mod.slow[k]*drive(mod.tau[k],mod.tau[1],row[0],e[1],e[k]);
   }
   for(int l=0;l<L;++l){
    Vec<ND>&u=H[l];double a=u[0],d=u[1];
    for(int k=0;k<ND;++k)u[k]=e[k]*u[k]+cf[k]*a+cs[k]*d;
   }
  }
 }
}
}
extern "C" int project_lc(int n,int k,const double*obs,const double*args,int count,const double*x,double*out) {
 if(k==4)project<4>(n,obs,args,count,x,out);
 else if(k==8)project<8>(n,obs,args,count,x,out);
 else return 1;
 return 0;
}

// Conditional Fisher information of the 2 coordinates log(sigma), log(T).
// Propagate the covariance of filtered means and their conditional tangents.
// The measured flux column is never touched. This unit is a numerical check.

#include <array>
namespace {
template<int N> void props(Mat<N>&m,const Vec<N>&e,const Vec<N>&a,const Vec<N>&b) {
  const Vec<N> U=m[0],V=m[1];
  for(int j=0;j<N;j++){
    double p=e[j]*m[j][0]+a[j]*U[0]+b[j]*V[0];
    double q=e[j]*m[j][1]+a[j]*U[1]+b[j]*V[1];
    for(int k=0;k<(j<ND?N:ND);k++)
      m[j][k]=(e[j]*m[j][k]+a[j]*U[k]+b[j]*V[k])*e[k]+p*a[k]+q*b[k];
  }
}
template<int N> void src(const Mat<N>&x,Vec<N> &p,Vec<N>&q,const Vec<N>&e,const Vec<N>&a,const Vec<N>&b){
  for(int j=0;j<N;j++){
    p[j]=e[j]*x[0][j]+a[j]*x[0][0]+b[j]*x[0][1];
    q[j]=e[j]*x[1][j]+a[j]*x[1][0]+b[j]*x[1][1];
  }
}
double level(Model& m,const double*x) {
  double f=1./(1.+exp(-x[15])),d=exp(x[24]);
  return exp(2*x[0])/(f*m.tau[1]/(m.tau[1]+d)+(1.-f)*m.tau[0]/(m.tau[0]+d));
}
template<int N> void full(int n, int k,const double*obs, const double*args, const double*x,double*ans) {
  // The state is rescaled to put the full sigma/sqrt(B) factor in P.
  // That makes the observation vector independent of BOTH coordinates.
  const double step=1.e-4;
  Vec<NP> plus,minus;
  std::copy_n(x,NP,plus.v); minus=plus; plus[1]+=step;minus[1]-=step;
  Model m(x,args),u(plus.v,args),r(minus.v,args);
  double b=level(m,x),bu=level(u,plus.v),br=level(r,minus.v);
  Mat<N> S{},Sa{},St{},Ua{},Ut{},Vaa{},Vat{},Vtt{};
  Vec<N> h{},e{},w{},v{},dw{},dv{},ph[4]{},pth[4]{};
  for(int z=0;z<4;z++){
    for(int j=0;j<ND;j++){
      ph[z][j]=std::sqrt(b)*dot(m.P[j],m.band[z]);
      pth[z][j]=(bu*dot(u.P[j],m.band[z])-br*dot(r.P[j],m.band[z]))/(2.*step*std::sqrt(b));
    }
  }
  for(int j=ND;j<N;j++)e[j]=1.;
  double aa=0.,at=0.,tt=0.;
  for(int t=0;t<n;t++){
    const double*row=obs+t*(k+6);int band=int(row[1]);
    for(int j=0;j<ND;j++)h[j]=m.band[band][j]/std::sqrt(b);
    std::copy_n(row+6,k,h.v+ND);
    Vec<N> q,qa,qt,K,Ka,Kt,ma,mt,aa0,at0,at1{},tt0;
    for(int j=0;j<N;j++){
      q[j]=(j<ND?ph[band][j]:h[j])-dot(S[j],h);
      qa[j]=2.*ph[band][j]-dot(Sa[j],h);
      qt[j]=pth[band][j]-dot(St[j],h);
      ma[j]=dot(Ua[j],h);mt[j]=dot(Ut[j],h);
      aa0[j]=dot(Vaa[j],h);at0[j]=dot(Vat[j],h);tt0[j]=dot(Vtt[j],h);
      for(int l=0;l<N;l++)at1[l]+=h[j]*Vat[j][l];
    }
    double D=dot(q,h)+row[2]+row[4]*m.jit[int(row[5])];
    double A=dot(qa,h),T=dot(qt,h),saa=dot(h,aa0),sat=dot(h,at0),stt=dot(h,tt0);
    aa+=(saa+.5*A*A/D)/D;at+=(sat+.5*A*T/D)/D;tt+=(stt+.5*T*T/D)/D;
    for(int j=0;j<N;j++){
      K[j]=q[j]/D;Ka[j]=(qa[j]-K[j]*A)/D;Kt[j]=(qt[j]-K[j]*T)/D;
    }
    for(int j=0;j<N;j++){
      double g=K[j],ga=Ka[j],gt=Kt[j],la=aa0[j]-g*saa,lat=at0[j]-g*sat,lt=tt0[j]-g*stt;
      for(int l=0;l<N;l++) {
        S[j][l]+=q[j]*K[l];
        Sa[j][l]+=qa[j]*K[l]+q[j]*Ka[l];
        St[j][l]+=qt[j]*K[l]+q[j]*Kt[l];
        Ua[j][l]+=q[j]*Ka[l]-ma[j]*K[l];
        Ut[j][l]+=q[j]*Kt[l]-mt[j]*K[l];
        Vaa[j][l]+=D*ga*Ka[l]-la*K[l]-g*aa0[l];
        Vat[j][l]+=D*ga*Kt[l]-lat*K[l]-g*at1[l];
        Vtt[j][l]+=D*gt*Kt[l]-lt*K[l]-g*tt0[l];
      }
    }
    // Simultaneous observations still update the filter. Their time
  // transition is the identity, so it contributes no time derivative.
  if(row[0]==0.)continue;
    for(int i=0;i<ND;i++)e[i]=exp(-row[0]/m.tau[i]);
    dw[0]=e[0]*row[0]/m.tau[0];dv[1]=e[1]*row[0]/m.tau[1];
    for(int i=2;i<ND;i++){
      int driver=(i>=slow_idx);
      double a=drive(m.tau[i],m.tau[driver],row[0],e[driver],e[i]),base=0.,lag=0.;
      derive(m.tau[i],m.tau[driver],row[0],e[driver],e[i],1.,1.,a,base,lag);
      if(!driver){w[i]=a;dw[i]=base;}else{v[i]=a;dv[i]=base;}
    }
    Vec<N> p,q0,pa,qa0,pt,qt0;
    src(S,p,q0,e,w,v);src(Ua,pa,qa0,e,w,v);src(Ut,pt,qt0,e,w,v);
    double a00=S[0][0],a01=S[0][1],a11=S[1][1];
    props(S,e,w,v);props(Sa,e,w,v);props(St,e,w,v);
    props(Ua,e,w,v);props(Ut,e,w,v);props(Vaa,e,w,v);props(Vat,e,w,v);props(Vtt,e,w,v);
    for(int j=0;j<N;j++)for(int l=0;l<(j<ND?N:ND);l++){
      double h1=p[j]*dw[l]+q0[j]*dv[l],h2=dw[j]*p[l]+dv[j]*q0[l];
      St[j][l]+=h1+h2; Ut[j][l]+=h1;
      Vat[j][l]+=pa[j]*dw[l]+qa0[j]*dv[l];
      Vtt[j][l]+=(pt[j]+a00*dw[j]+a01*dv[j])*dw[l]+(qt0[j]+a01*dw[j]+a11*dv[j])*dv[l]
                    +dw[j]*pt[l]+dv[j]*qt0[l];
    }
  }
  ans[0]=aa;ans[1]=at;ans[2]=tt;
}
}
extern "C" int infoqt(int n,int k,const double* obs,const double*args,int count,const double*x,double*out){
 if(k>28||k<0||n<1)return 1;
 for(int j=0;j<count;j++){
  if(k<=8)full<ND+8>(n,k,obs,args,x+26*j,out+3*j);
  else if(k<=14)full<ND+14>(n,k,obs,args,x+26*j,out+3*j);
  else if(k<=20)full<ND+20>(n,k,obs,args,x+26*j,out+3*j);
  else full<ND+28>(n,k,obs,args,x+26*j,out+3*j);
 }
 return 0;
}

// Sparse, independent visit indicators. E selects the eligible band rows.
// With a ~ N(0, I) the extra flux is s E a on active visits. Whitening E
// with the SAME innovations as the data gives H = I + s^2 E' C^-1 E
// and h = s E' C^-1 (y - mu). A visit contributes either no columns, or
// all its selected columns. Each branch includes its Gaussian determinant.
namespace {
struct VisitTree {
 int m, stride;
 const int *group;
 double log_odds;
 std::vector<double> work;

 VisitTree(int count, const int *g, double odds):
   m(count), stride(m*(m+1)), group(g), log_odds(std::log(odds)),
   work((2*m+1)*(stride+m)) {}

 // H has m rows, with h appended. For gradients return E[a] in column m
 // and E[a a'] in the upper triangle of moments. The lower triangle is unused.
 double sum(int i,const double *H,double *moments) {
  if(i==m)return 0.;
  bool first=!i || group[i]!=group[i-1];
  int skip=i+1;
  while(skip<m && group[skip]==group[i])++skip;
  double *next=work.data()+i*stride;
  double *off=work.data()+m*stride+i*(stride+m);
  double clean=first ? sum(skip,H,moments?off:nullptr) : 0.;

  // Gaussian elimination for this band's independent additive flux.
  const double *p=H+i*(m+1);
  double v=1./p[i], a=p[m]*v;
  for(int j=i+1;j<m;++j)
   for(int l=j;l<=m;++l){
    int k=j*(m+1)+l;
    next[k]=H[k]-p[j]*v*p[l];
   }
  double on=sum(i+1,next,moments)+.5*(p[m]*a-std::log(p[i]));
  if(moments) {
   // Conditional add-back: a_i | a_{>i} has variance v and a linear mean.
   double *u=moments+i*(m+1);
   u[m]=a;
   for(int j=i+1;j<m;++j)u[m]-=v*p[j]*moments[j*(m+1)+m];
   u[i]=v+a*u[m];
   for(int j=i+1;j<m;++j){
    double cross=a*moments[j*(m+1)+m];
    for(int l=i+1;l<m;++l)
     cross-=v*p[l]*moments[std::min(j,l)*(m+1)+std::max(j,l)];
    u[j]=cross;
    u[i]-=v*p[j]*cross;
   }
  }
  if(!first)return on;
  on+=log_odds;
  double top=std::max(clean,on);
  double c=std::exp(clean-top),b=std::exp(on-top);
  if(moments){
   // Per-visit posterior probabilities, repeated for its flagged rows.
   for(int j=i;j<skip;++j)moments[stride+j]=b/(b+c);
   for(int j=skip;j<m;++j)
    moments[stride+j]=(b*moments[stride+j]+c*off[stride+j])/(b+c);
   for(int j=i;j<m;++j)
    for(int l=j;l<=m;++l){
     int k=j*(m+1)+l;
     moments[k]=(b*moments[k]+(j>=skip ? c*off[k] : 0.))/(b+c);
    }
  }
  return top+std::log(b+c);
 }
};

template<int N> int visit_batch(int n,int k,const double *obs,const double *args,
 int count,const double *x,const int *ix,const int *group,int m,int ng,
 double scale,double odds,double *out,double *moments) {
 std::vector<Step<N>> rows(n);
 std::vector<Vec<N>> col(m);
 VisitTree tree(m,group,odds);
 std::vector<double> H(tree.stride),signal(m);
 std::vector<int> basis(n,-1);
 for(int a=0;a<m;++a){
  if(basis[ix[a]]!=-1)return 1;
  basis[ix[a]]=a;
 }
 for(int h=0;h<count;++h,x+=NP){
  double loss=run<N,true,false>(n,k,obs,args,x,nullptr,rows.data());
  if(!(loss<1.e95)){
   out[h]=1.e100;
   continue;
  }
  std::fill(H.begin(),H.end(),0.);
  std::fill(col.begin(),col.end(),Vec<N>{});
  for(int a=0;a<m;++a)H[a*(m+1)+a]=1.;
  Model model(x,args);
  Vec<N> design{};
  int used=0;
  for(int i=0;i<n;++i){
   used=std::max(used,basis[i]+1);
   if(!used)continue;
   const auto& step=rows[i];
   const double *row=obs+i*(k+6);
   std::copy_n(model.band[int(row[1])].v,ND,design.v);
   std::copy_n(row+6,k,design.v+ND);
   for(int a=0;a<used;++a){
    auto& v=col[a];
    signal[a]=(a==basis[i]?scale:0.)-dot(design,v);
    double weight=signal[a]/step.d;
    for(int j=0;j<N;++j)v[j]+=step.q[j]*weight;
    if(row[0]!=0.){
     double s0=v[0],s1=v[1];
     for(int j=0;j<ND;++j)v[j]=step.e[j]*v[j]+step.b[j]*s0+step.c[j]*s1;
    }
    H[a*(m+1)+m]+=weight*step.r;
    for(int b=0;b<=a;++b)H[b*(m+1)+a]+=weight*signal[b];
   }
  }
  out[h]=loss+ng*std::log1p(odds)-tree.sum(0,H.data(),moments);
 }
 return 0;
}
} // namespace

extern "C" int visit_likelihood(int n,int k,const double *o,const double *b,
 int count,const double *x,const int *ix,const int *g,int m,int ng,
 double scale,double odds,double *out,double *moments) {
 if(m<1||m>64||ng<1||ng>20||k<0||k>24||!(scale>0&&odds>0)
    ||(moments&&count!=1)||g[0]!=0||g[m-1]!=ng-1)return 1;
 for(int j=0;j<m;++j)
  if(ix[j]<0||ix[j]>=n||(j&&(g[j]<g[j-1]||g[j]-g[j-1]>1)))return 1;
 if(k==0)return visit_batch<ND>(n,k,o,b,count,x,ix,g,m,ng,scale,odds,out,moments);
 if(k<=4)return visit_batch<ND+4>(n,k,o,b,count,x,ix,g,m,ng,scale,odds,out,moments);
 if(k<=10)return visit_batch<ND+10>(n,k,o,b,count,x,ix,g,m,ng,scale,odds,out,moments);
 if(k<=16)return visit_batch<ND+16>(n,k,o,b,count,x,ix,g,m,ng,scale,odds,out,moments);
 return visit_batch<ND+24>(n,k,o,b,count,x,ix,g,m,ng,scale,odds,out,moments);
}
