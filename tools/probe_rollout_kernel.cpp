// Pure numerical offline kernel. No devices, threads, network or filesystem I/O.
#include <algorithm>
#include <cmath>

extern "C" int probe_rollout(
    int n, const double* t, const double* command_q, const double* command_v,
    const double* kp, const double* kd, const double* ff,
    const double* geometry, const double* parameters,
    double initial_q, double initial_v, double delay_s,
    int substeps, double* out_q, double* out_v) {
    if (n < 2 || substeps < 1) return 1;
    const double mass = geometry[0] * parameters[0];
    const double fc = parameters[1], excess = parameters[2];
    const double width = parameters[3], offset = parameters[4];
    const double gscale = parameters[5], viscous = parameters[6];
    if (!(mass > 0. && width > 0.)) return 2;
    double q = initial_q, v = initial_v;
    out_q[0] = q; out_v[0] = v;
    for (int i = 0; i < n-1; ++i) {
        const double h = (t[i+1]-t[i]) / substeps;
        if (!(h > 0.)) return 3;
        for (int step = 0; step < substeps; ++step) {
            const int j = ((step+.5)*h < delay_s) ? std::max(0,i-1) : i;
            const double damping = std::min(kd[j],5.);
            const double angle = q-geometry[3];
            const double gravity = gscale*(geometry[1]*std::cos(angle)+geometry[2]*std::sin(angle))+offset;
            const double motor = std::clamp(kp[j]*(command_q[j]-q)+damping*(command_v[j]-v)+ff[j],-27.,27.);
            const double rhs = mass*v+h*(motor+damping*v-gravity);
            const double dry = fc+excess*std::exp(-std::pow(v/width,2.));
            v = std::copysign(std::max(0.,std::abs(rhs)-h*dry)/(mass+h*(damping+viscous)),rhs);
            q += h*v;
        }
        if (!std::isfinite(q) || !std::isfinite(v)) return 4;
        out_q[i+1] = q; out_v[i+1] = v;
    }
    return 0;
}
