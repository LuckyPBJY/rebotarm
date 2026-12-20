// Offline set-valued stiction and instantaneous static-to-kinetic transition.
// Recorded commands are inputs. No measured state is fed back after init.
#include <algorithm>
#include <cmath>
#include <cstdint>

static double force(double q, const double *u, const double *c,const double*spatial) {
    const double a=q-c[3];
    double potential_gradient=0;
    if(spatial)for(int i=0;i<2;++i)
        potential_gradient+=spatial[3*i+1]*std::cos(spatial[3*i]*q)+spatial[3*i+2]*std::sin(spatial[3*i]*q);
    return u[2]*(u[0]-q)+u[3]*u[1]+u[4]-potential_gradient
        -c[4]*std::cos(a)-c[5]*std::sin(a)-c[6];
}

static void rhs(double q,double v,double direction,const double*u,const double*c,double *dq,double*dv,const double*spatial){
    const double fc=direction>0?c[7]:c[8];
    *dq=v;*dv=(force(q,u,c,spatial)-(u[3]+c[11])*v-direction*fc)/c[0];
}

static void step(double q,double v,double h,double dir,const double*u,const double*c,double*out,const double*spatial){
    double a[2],b[2],d[2],e[2];
    rhs(q,v,dir,u,c,a,a+1,spatial);
    rhs(q+.5*h*a[0],v+.5*h*a[1],dir,u,c,b,b+1,spatial);
    rhs(q+.5*h*b[0],v+.5*h*b[1],dir,u,c,d,d+1,spatial);
    rhs(q+h*d[0],v+h*d[1],dir,u,c,e,e+1,spatial);
    out[0]=q+h*(a[0]+2*b[0]+2*d[0]+e[0])/6;
    out[1]=v+h*(a[1]+2*b[1]+2*d[1]+e[1])/6;
}

static int rollout(int n,const double*epochs,int nc,const double*ct,
    const double*commands,const double*c,double hmax,double*out,const double*spatial,const double*aging=nullptr){
    // M,q0,v0,Gorigin,Gcos,Gsin,bias,Fc+,Fc-,Fs+,Fs-,B
    if(n<1||nc<1||ct[0]>0||!(c[0]>0&&hmax>0)||c[9]<c[7]||c[10]<c[8])return 1;
    if(aging&&!(aging[0]>=0&&aging[1]>=0&&aging[2]>0&&aging[3]>=0&&aging[3]<=1))return 1;
    double q=c[1],v=c[2],time=0;int call=0;std::uint64_t steps=0;
    double strength=aging?aging[3]:0.;const int dim=aging?3:2;
    while(call+1<nc&&ct[call+1]<=0)++call;
    out[0]=q;out[1]=v;
    if(aging)out[2]=strength;
    for(int i=1;i<n;++i){
        while(time<epochs[i]-1e-12){
            while(call+1<nc&&ct[call+1]<=time+1e-12)++call;
            double boundary=epochs[i];
            if(call+1<nc)boundary=std::min(boundary,ct[call+1]);
            if(boundary-time<=1e-12){time=boundary;continue;}
            const double*u=commands+5*call;
            const double drive=force(q,u,c,spatial);
            const double dir=v==0?std::copysign(1.,drive):std::copysign(1.,v);
            const double fsp=c[9]+(aging?aging[0]*strength:0.);
            const double fsn=c[10]+(aging?aging[1]*strength:0.);
            if(v==0&&drive<=fsp&&drive>=-fsn){
                // Static equality is admissible, with no hidden creep state.
                if(aging)strength=1.-(1.-strength)*std::exp(-(boundary-time)/aging[2]);
                time=boundary;continue;
            }
            // During slip, force is the kinetic law; the static capacity is
            // NOT a continuously applied sliding-friction force.
            if(aging)strength=0.;
            double h=std::min(hmax,boundary-time),next[2];
            if(++steps>10000000)return 2;
            step(q,v,h,dir,u,c,next,spatial);
            if(v!=0&&next[1]*v<=0){
                // Locate a true stop, then reconsider the static inequality.
                double lo=0,hi=h;
                for(int k=0;k<35;++k){
                    double mid=(lo+hi)/2,trial[2];step(q,v,mid,dir,u,c,trial,spatial);
                    if(trial[1]*v>0)lo=mid;else hi=mid;
                }
                h=hi;step(q,v,h,dir,u,c,next,spatial);next[1]=0;
            }
            q=next[0];v=next[1];time+=h;
            if(!std::isfinite(q)||!std::isfinite(v)||std::abs(v)>100)return 3;
        }
        out[dim*i]=q;out[dim*i+1]=v;
        if(aging)out[dim*i+2]=strength;
    }
    return 0;
}

extern "C" int hybrid_friction_rollout(int n,const double*t,int nc,const double*ct,
    const double*u,const double*c,double hmax,double*out){
    return rollout(n,t,nc,ct,u,c,hmax,out,nullptr);
}

extern "C" int hybrid_spatial_rollout(int n,const double*t,int nc,const double*ct,
    const double*u,const double*c,const double*spatial,double hmax,double*out){
    return rollout(n,t,nc,ct,u,c,hmax,out,spatial);
}

extern "C" int hybrid_aging_rollout(int n,const double*t,int nc,const double*ct,
    const double*u,const double*c,const double*spatial,const double*aging,double hmax,double*out){
    return rollout(n,t,nc,ct,u,c,hmax,out,spatial,aging);
}
