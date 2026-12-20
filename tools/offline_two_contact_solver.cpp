// Offline two-inertia system with independent motor/load stick-slip contacts.
// No device, communication, or recorded-state reset operations.
#include <algorithm>
#include <cmath>
#include <cstdint>

static void applied(const double*y,const double*u,const double*c,double*f){
    const double delta=y[0]-y[2],relative=y[1]-y[3];
    const double transfer=c[2]*delta+c[3]*relative;
    const double angle=y[2]-c[8];
    const double gravity=c[9]*std::cos(angle)+c[10]*std::sin(angle)+c[11];
    f[0]=u[2]*(u[0]-y[0])+u[3]*(u[1]-y[1])+u[4]-transfer-c[16]*y[1];
    f[1]=transfer-gravity-c[17]*y[3];
}

static void rhs(const double*y,const double*u,const double*c,const bool*locked,
                const double*direction,double*out){
    double force[2];applied(y,u,c,force);
    for(int i=0;i<2;++i){
        out[2*i]=locked[i]?0.:y[2*i+1];
        out[2*i+1]=locked[i]?0.:(force[i]-direction[i]*c[12+2*i])/c[i];
    }
}

static void step(const double*y,double h,const double*u,const double*c,
                 const bool*locked,const double*direction,double*out){
    double k[4][4],trial[4];rhs(y,u,c,locked,direction,k[0]);
    for(int i=0;i<4;++i)trial[i]=y[i]+.5*h*k[0][i];
    rhs(trial,u,c,locked,direction,k[1]);
    for(int i=0;i<4;++i)trial[i]=y[i]+.5*h*k[1][i];
    rhs(trial,u,c,locked,direction,k[2]);
    for(int i=0;i<4;++i)trial[i]=y[i]+h*k[2][i];
    rhs(trial,u,c,locked,direction,k[3]);
    for(int i=0;i<4;++i)out[i]=y[i]+h*(k[0][i]+2*k[1][i]+2*k[2][i]+k[3][i])/6.;
}

extern "C" int two_contact_rollout(int n,const double*t,int nc,const double*ct,
        const double*commands,const double*c,double hmax,double*out){
    // Jm,Jl,K,C,qm0,vm0,ql0,vl0,Gorigin,Gcos,Gsin,bias,
    // Fmotor_kin,Fmotor_static,Fload_kin,Fload_static,Bmotor,Bload.
    if(n<1||nc<1||ct[0]>0||!(c[0]>0&&c[1]>0&&hmax>0))return 1;
    double y[4]={c[4],c[5],c[6],c[7]},time=0.;bool force_unlock[2]={false,false};
    int call=0;std::uint64_t steps=0;
    while(call+1<nc&&ct[call+1]<=0)++call;
    for(int j=0;j<4;++j)out[j]=y[j];
    for(int observation=1;observation<n;++observation){
        while(time<t[observation]-1e-12){
            while(call+1<nc&&ct[call+1]<=time+1e-12)++call;
            double boundary=t[observation];
            if(call+1<nc)boundary=std::min(boundary,ct[call+1]);
            if(boundary-time<=1e-12){time=boundary;continue;}
            if(++steps>20000000)return 2;
            const double*u=commands+5*call;
            double force[2],direction[2];bool locked[2];applied(y,u,c,force);
            for(int i=0;i<2;++i){
                locked[i]=y[2*i+1]==0.&&std::abs(force[i])<=c[13+2*i]&&!force_unlock[i];
                direction[i]=std::copysign(1.,y[2*i+1]==0.?force[i]:y[2*i+1]);
                force_unlock[i]=false;
            }
            if(locked[0]&&locked[1]){time=boundary;continue;}
            double h=std::min(hmax,boundary-time),next[4],end_force[2];
            step(y,h,u,c,locked,direction,next);applied(next,u,c,end_force);
            bool stop[2]={false,false},unlock[2]={false,false};double event_time[2]={h,h};
            for(int i=0;i<2;++i){
                stop[i]=!locked[i]&&y[2*i+1]!=0.&&next[2*i+1]*y[2*i+1]<=0.;
                unlock[i]=locked[i]&&std::abs(end_force[i])>c[13+2*i];
                if(!stop[i]&&!unlock[i])continue;
                double lo=0.,hi=h;
                for(int iteration=0;iteration<38;++iteration){
                    const double mid=.5*(lo+hi);double trial[4],trial_force[2];
                    step(y,mid,u,c,locked,direction,trial);
                    bool crossed;
                    if(stop[i])crossed=trial[2*i+1]*y[2*i+1]<=0.;
                    else{applied(trial,u,c,trial_force);crossed=std::abs(trial_force[i])>c[13+2*i];}
                    if(crossed)hi=mid;else lo=mid;
                }
                event_time[i]=hi;
            }
            const double accepted=std::min(event_time[0],event_time[1]);
            if(accepted<h)step(y,accepted,u,c,locked,direction,next);
            for(int i=0;i<2;++i){
                if((stop[i]||unlock[i])&&std::abs(event_time[i]-accepted)<1e-10){
                    if(stop[i])next[2*i+1]=0.;
                    if(unlock[i])force_unlock[i]=true;
                }
            }
            for(int i=0;i<4;++i){
                y[i]=next[i];if(!std::isfinite(y[i])||std::abs(y[i])>1000)return 3;
            }
            time+=accepted;
        }
        for(int j=0;j<4;++j)out[4*observation+j]=y[j];
    }
    return 0;
}
