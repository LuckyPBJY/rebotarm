// Offline slip-weakening/rest-recovery hypothesis; no device operations.
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" int strength_history_rollout(int n, const double* epochs, int nc,
    const double* ct, const double* commands, const double* c, double hmax, double* out) {
    // M,q0,v0,Gorigin,Gcos,Gsin,bias,Fc,excess+,excess-,B,recovery,slip,S0
    if(n<1 || nc<1 || ct[0]>0 || !(c[0]>0 && c[11]>0 && c[12]>0 && hmax>0)) return 1;
    double q=c[1],v=c[2],s=c[13],time=0;int call=0;std::uint64_t steps=0;
    while(call+1<nc && ct[call+1]<=0) ++call;
    out[0]=q;out[1]=v;out[2]=s;
    for(int i=1;i<n;++i){
        while(time<epochs[i]-1e-12){
            while(call+1<nc && ct[call+1]<=time+1e-12) ++call;
            double h=std::min(hmax,epochs[i]-time);
            if(call+1<nc) h=std::min(h,ct[call+1]-time);
            if(!(h>0) || ++steps>10000000) return 2;
            const double* u=commands+5*call;
            const double a=q-c[3];const double g=c[4]*std::cos(a)+c[5]*std::sin(a)+c[6];
            const double drive=u[2]*(u[0]-q)+u[3]*u[1]+u[4]-g;
            const double direction=std::abs(v)>1e-12?v:drive;
            const double excess=direction>=0?c[8]:c[9];
            const double lambda=h/c[11]+std::abs(v)*h/c[12];
            const double equilibrium=(h/c[11])/lambda;
            const double decay=std::exp(-lambda);
            const double next_s=equilibrium+(s-equilibrium)*decay;
            const double mean_decay=lambda<1e-8?1-lambda/2:-std::expm1(-lambda)/lambda;
            const double mean_s=equilibrium+(s-equilibrium)*mean_decay;
            if(std::abs(v)<=1e-12 && std::abs(drive)<=c[7]+excess*mean_s){v=0;}
            else{
                const double impulse=c[0]*v+h*drive;
                const double next=std::copysign(std::max(std::abs(impulse)-h*(c[7]+excess*mean_s),0.),impulse)/(c[0]+h*(u[3]+c[10]));
                v=v*next<0?0:next;
            }
            s=std::clamp(next_s,0.,1.);q+=h*v;time+=h;
            if(!std::isfinite(q) || !std::isfinite(v) || std::abs(v)>100) return 3;
        }
        out[3*i]=q;out[3*i+1]=v;out[3*i+2]=s;
    }
    return 0;
}
