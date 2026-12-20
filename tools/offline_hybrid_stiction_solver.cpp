// Pure offline rigid joint with an exact static/kinetic mode distinction.
// This is a hypothesis, not an identified mechanical model or controller.
#include <algorithm>
#include <cmath>
#include <cstdint>

extern "C" int hybrid_stiction_rollout(
    int n, const double* times, int nc, const double* ct, const double* command,
    const double* c, double hmax, double* states) {
    // M,q0,v0,gravity_origin,gcos,gsin,bias,Fc,Fs_excess_pos,Fs_excess_neg,B
    if (n < 2 || nc < 1 || !(c[0] > 0) || !(hmax > 0)) return 1;
    double q = c[1], v = c[2], time = 0;
    int call = -1; uint64_t steps = 0;
    while (call + 1 < nc && ct[call + 1] <= 0) ++call;
    if (call < 0) return 2;
    states[0] = q; states[1] = v;
    for (int i = 1; i < n; ++i) {
        while (time < times[i] - 1e-12) {
            while (call + 1 < nc && ct[call + 1] <= time + 1e-12) ++call;
            double h = std::min(hmax, times[i] - time);
            if (call + 1 < nc) h = std::min(h, ct[call + 1] - time);
            if (!(h > 0) || ++steps > 10000000) return 3;
            const double* u = command + 5 * call;
            const double angle = q - c[3];
            const double load = c[4] * std::cos(angle) + c[5] * std::sin(angle) + c[6];
            const double drive = u[2] * (u[0] - q) + u[3] * u[1] + u[4] - load;
            if (std::abs(v) <= 1e-12 &&
                std::abs(drive) <= c[7] + (drive >= 0 ? c[8] : c[9])) {
                v = 0;
            } else {
                // Backward damping and Coulomb impulse. A zero crossing sticks
                // for the remaining step, then next step rechecks breakaway.
                const double impulse = c[0] * v + h * drive;
                const double next = std::copysign(
                    std::max(std::abs(impulse) - h * c[7], 0.), impulse)
                    / (c[0] + h * (u[3] + c[10]));
                v = (v * next < 0) ? 0. : next;
            }
            q += h * v; time += h;
            if (!std::isfinite(q) || !std::isfinite(v) || std::abs(v) > 100.) return 4;
        }
        states[2 * i] = q; states[2 * i + 1] = v;
    }
    return 0;
}
