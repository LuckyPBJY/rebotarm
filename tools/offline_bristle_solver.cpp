// Pure offline arithmetic. No SDK, serial, threads, or hardware operations.
#include <algorithm>
#include <cmath>
#include <cstddef>

static void advance_force(double initial, double displacement, double duration,
                          double fc, double excess, double width, double stiffness,
                          double &final, double &average) {
    if (std::abs(displacement) < 1e-30) {
        final = average = initial;
        return;
    }
    const double velocity = displacement / duration;
    const double limit = fc + excess * std::exp(-std::pow(velocity / width, 2.));
    const double target = std::copysign(limit, displacement);
    const double distance = stiffness * std::abs(displacement) / limit;
    const double decay = std::exp(-distance);
    const double mean_decay = distance < 1e-8 ? 1. - distance / 2. : -std::expm1(-distance) / distance;
    final = target + (initial - target) * decay;
    average = target + (initial - target) * mean_decay;
}

extern "C" void bristle_intervals(std::size_t n, const double *dq, const double *dt,
        double fc, double excess, double width, double stiffness, double initial,
        double viscous, double *force_average) {
    double state = initial;
    for (std::size_t i = 0; i < n; ++i) {
        double next, average;
        advance_force(state, dq[i], dt[i], fc, excess, width, stiffness, next, average);
        force_average[i] = average + viscous * dq[i] / dt[i];
        state = next;
    }
}

extern "C" void bristle_rollout(std::size_t n, const double *epochs,
        std::size_t command_count, const double *command_epochs, const double *commands,
        double mass, double position, double velocity, double gravity_origin,
        double gcos, double gsin, double bias, double fc, double excess, double width,
        double stiffness, double viscous, double force_state, double maximum_step,
        double *positions, double *velocities) {
    double time = 0.;
    std::size_t command = 0;
    while (command + 1 < command_count && command_epochs[command + 1] <= 0.) ++command;
    const double numerical_step = std::min(maximum_step, .05 * std::sqrt(mass / stiffness));
    positions[0] = position; velocities[0] = velocity;
    for (std::size_t i = 1; i < n; ++i) {
        while (time < epochs[i] - 1e-12) {
            while (command + 1 < command_count && command_epochs[command + 1] <= time + 1e-12) ++command;
            const double next_command = command + 1 < command_count ? command_epochs[command + 1] : INFINITY;
            const double step = std::min(numerical_step, std::min(epochs[i] - time, next_command - time));
            if (step <= 1e-12) { time = std::min(epochs[i], next_command); continue; }
            const double *u = commands + 5 * command;
            const double angle = position - gravity_origin;
            const double gravity = gcos * std::cos(angle) + gsin * std::sin(angle) + bias;
            double next_force, average;
            advance_force(force_state, velocity * step, step, fc, excess, width,
                          stiffness, next_force, average);
            const double drive = u[2] * (u[0] - position) + u[3] * u[1] + u[4] - gravity;
            velocity = (mass * velocity + step * (drive - average)) / (mass + step * (u[3] + viscous));
            position += step * velocity;
            force_state = next_force;
            time += step;
        }
        positions[i] = position; velocities[i] = velocity;
    }
}
