// Conditional friction-history model for OFFLINE identification only.
// No devices, threads, network or filesystem I/O.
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
    const double recovery_s = parameters[3], offset = parameters[4];
    const double slip_distance = parameters[6];
    if (!(mass > 0. && recovery_s > 0. && slip_distance > 0.)) return 2;
    double q = initial_q, v = initial_v;
    // Every captured probe starts after a supported stationary warm-up.
    // This is a disclosed model assumption, not a measured friction state.
    double strength = 1.;
    out_q[0] = q; out_v[0] = v;
    for (int i = 0; i < n-1; ++i) {
        const double h = (t[i+1]-t[i]) / substeps;
        if (!(h > 0.)) return 3;
        for (int step = 0; step < substeps; ++step) {
            const int j = ((step+.5)*h < delay_s) ? std::max(0,i-1) : i;
            const double damping = std::min(kd[j],5.);
            const double angle = q-geometry[3];
            const double gravity = geometry[1]*std::cos(angle)+geometry[2]*std::sin(angle)+offset;
            const double motor = std::clamp(kp[j]*(command_q[j]-q)+damping*(command_v[j]-v)+ff[j],-27.,27.);
            const double rhs = mass*v+h*(motor+damping*v-gravity);
            strength = (strength+h/recovery_s)/(1.+h/recovery_s+h*std::abs(v)/slip_distance);
            const double dry = fc+excess*strength;
            v = std::copysign(std::max(0.,std::abs(rhs)-h*dry)/(mass+h*damping),rhs);
            q += h*v;
        }
        if (!std::isfinite(q) || !std::isfinite(v)) return 4;
        out_q[i+1] = q; out_v[i+1] = v;
    }
    return 0;
}
