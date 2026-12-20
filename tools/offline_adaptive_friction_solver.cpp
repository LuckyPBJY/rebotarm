// Pure offline Dormand-Prince5(4) arithmetic with error control.
// Coefficients cross-checked against the installed SciPy RK45 implementation.
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>

static double gravity(double q, const double *p) {
    return p[4] * std::cos(q - p[3]) + p[5] * std::sin(q - p[3]) + p[6];
}

static void rhs(bool elastic, const double *y, const double *u, const double *p, double *out) {
    const double v = y[1];
    const double limit = p[7] + p[8] * std::exp(-std::pow(v / p[9], 2.));
    const double drive = u[2] * (u[0] - y[0]) + u[3] * (u[1] - v) + u[4];
    out[0] = v;
    if (elastic) {
        const double transfer = p[15] * (y[0] - y[2]) + p[16] * (v - y[3]);
        out[1] = (drive - transfer - y[4] - p[11] * v) / (p[0] * p[14]);
        out[2] = y[3]; out[3] = (transfer - gravity(y[2], p)) / (p[0] * (1. - p[14]));
        out[4] = p[10] * (v - std::abs(v) * y[4] / limit);
    } else {
        out[1] = (drive - gravity(y[0], p) - y[2] - p[11] * v) / p[0];
        out[2] = p[10] * (v - std::abs(v) * y[2] / limit);
    }
}

extern "C" int adaptive_friction_rollout(int elastic_flag, std::size_t n, const double *epochs,
        std::size_t command_count, const double *command_epochs, const double *commands,
        const double *p, double tolerance, double *states, std::uint64_t *statistics) {
    const bool elastic = elastic_flag != 0; const int dim = elastic ? 5 : 3;
    if (n < 1 || command_count < 1 || command_epochs[0] > 0. || !(tolerance > 0.)) return 3;
    const double A[6][6] = {
        {0.,0.,0.,0.,0.,0.}, {1./5.,0.,0.,0.,0.,0.}, {3./40.,9./40.,0.,0.,0.,0.},
        {44./45.,-56./15.,32./9.,0.,0.,0.},
        {19372./6561.,-25360./2187.,64448./6561.,-212./729.,0.,0.},
        {9017./3168.,-355./33.,46732./5247.,49./176.,-5103./18656.,0.}};
    const double B[6] = {35./384.,0.,500./1113.,125./192.,-2187./6784.,11./84.};
    const double E[7] = {-71./57600.,0.,71./16695.,-71./1920.,17253./339200.,-22./525.,1./40.};
    double y[5] = {p[1],p[2],0.,0.,0.};
    double absolute[5] = {1e-11,1e-10,1e-9,0.,0.};
    if (elastic) {
        y[2] = y[0]; y[3] = y[1];
        for (int iteration = 0; iteration < 50; ++iteration) {
            const double angle = y[2] - p[3];
            const double derivative = -p[4] * std::sin(angle) + p[5] * std::cos(angle);
            const double step = std::clamp((p[15] * (y[0] - y[2]) - gravity(y[2], p)) / (p[15] + derivative), -.1, .1);
            y[2] += step; if (std::abs(step) < 1e-12) break;
        }
        y[4] = p[12] - p[15] * (y[0] - y[2]);
        absolute[2] = 1e-11; absolute[3] = 1e-10; absolute[4] = 1e-9;
    } else y[2] = p[12] - p[13] - p[6];
    for (int i = 0; i < dim; ++i) { absolute[i] *= tolerance / 1e-8; states[i] = y[i]; }
    double time = 0., suggested = .0005; std::size_t command = 0;
    std::uint64_t accepted = 0, rejected = 0, evaluations = 0;
    while (command + 1 < command_count && command_epochs[command + 1] <= 0.) ++command;
    for (std::size_t observation = 1; observation < n; ++observation) {
        while (time < epochs[observation] - 1e-12) {
            if (accepted + rejected > 2000000) return 1;
            while (command + 1 < command_count && command_epochs[command + 1] <= time + 1e-12) ++command;
            const double next_command = command + 1 < command_count ? command_epochs[command + 1] : INFINITY;
            const double boundary = std::min(epochs[observation], next_command);
            if (boundary - time <= 1e-12) { time = boundary; continue; }
            const double h = std::min(suggested, boundary - time);
            if (h < 16 * std::numeric_limits<double>::epsilon() * std::max(1., std::abs(time))) return 2;
            double k[7][5] = {}, trial[5] = {}, next[5] = {};
            rhs(elastic, y, commands + 5 * command, p, k[0]);
            for (int stage = 1; stage < 6; ++stage) {
                for (int i = 0; i < dim; ++i) {
                    double sum = 0.; for (int j = 0; j < stage; ++j) sum += A[stage][j] * k[j][i];
                    trial[i] = y[i] + h * sum;
                }
                rhs(elastic, trial, commands + 5 * command, p, k[stage]);
            }
            for (int i = 0; i < dim; ++i) {
                double sum = 0.; for (int j = 0; j < 6; ++j) sum += B[j] * k[j][i];
                next[i] = y[i] + h * sum;
            }
            rhs(elastic, next, commands + 5 * command, p, k[6]); evaluations += 7;
            double squared = 0.;
            for (int i = 0; i < dim; ++i) {
                double error = 0.; for (int j = 0; j < 7; ++j) error += E[j] * k[j][i];
                const double normalized = h * error / (absolute[i] + tolerance * std::max(std::abs(y[i]), std::abs(next[i])));
                squared += normalized * normalized;
            }
            const double norm = std::sqrt(squared / dim);
            if (std::isfinite(norm) && norm <= 1.) {
                for (int i = 0; i < dim; ++i) { if (!std::isfinite(next[i])) return 2; y[i] = next[i]; }
                time += h; ++accepted;
                suggested = std::min(.02, h * (norm == 0. ? 5. : std::clamp(.9 * std::pow(norm, -.2), .2, 5.)));
            } else {
                ++rejected;
                suggested = h * (std::isfinite(norm) ? std::clamp(.9 * std::pow(norm, -.2), .1, .9) : .1);
                if (suggested < 16 * std::numeric_limits<double>::epsilon() * std::max(1., std::abs(time))) return 2;
            }
        }
        for (int i = 0; i < dim; ++i) states[observation * dim + i] = y[i];
    }
    statistics[0] = accepted; statistics[1] = rejected; statistics[2] = evaluations; statistics[3] = dim;
    return 0;
}
