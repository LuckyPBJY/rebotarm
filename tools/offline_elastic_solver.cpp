// Offline two-inertia hypothesis. No motor/SDK/serial operations.
#include "offline_bristle_solver.cpp"

extern "C" void elastic_bristle_rollout(std::size_t n, const double *epochs,
        std::size_t command_count, const double *command_epochs, const double *commands,
        double total_mass, double position, double velocity, double gravity_origin,
        double gcos, double gsin, double bias, double fc, double excess, double width,
        double bristle_stiffness, double viscous, double initial_motor_torque,
        double maximum_step, double motor_fraction, double transmission_stiffness,
        double transmission_damping, double *positions, double *velocities,
        double *load_positions) {
    const double motor_mass = total_mass * motor_fraction;
    const double load_mass = total_mass - motor_mass;
    double load_position = position;
    // Initial load equilibrium is a declared latent state, not a measured
    // replacement. Solve k*(qm-ql)=G(ql) with a bounded Newton iteration.
    for (int i = 0; i < 30; ++i) {
        const double angle = load_position - gravity_origin;
        const double gravity = gcos * std::cos(angle) + gsin * std::sin(angle) + bias;
        const double derivative = -gcos * std::sin(angle) + gsin * std::cos(angle);
        const double residual = transmission_stiffness * (position - load_position) - gravity;
        const double increment = std::clamp(residual / (transmission_stiffness + derivative), -.1, .1);
        load_position += increment;
        if (std::abs(increment) < 1e-12) break;
    }
    double load_velocity = velocity;
    double friction = initial_motor_torque - transmission_stiffness * (position - load_position);
    double time = 0.; std::size_t command = 0;
    while (command + 1 < command_count && command_epochs[command + 1] <= 0.) ++command;
    positions[0] = position; velocities[0] = velocity; load_positions[0] = load_position;
    for (std::size_t i = 1; i < n; ++i) {
        while (time < epochs[i] - 1e-12) {
            while (command + 1 < command_count && command_epochs[command + 1] <= time + 1e-12) ++command;
            const double next_command = command + 1 < command_count ? command_epochs[command + 1] : INFINITY;
            const double h = std::min(maximum_step, std::min(epochs[i] - time, next_command - time));
            if (h <= 1e-12) { time = std::min(epochs[i], next_command); continue; }
            const double *u = commands + 5 * command;
            const double angle = load_position - gravity_origin;
            const double gravity = gcos * std::cos(angle) + gsin * std::sin(angle) + bias;
            const double friction_limit = fc + excess * std::exp(-std::pow(velocity / width, 2.));
            const double relaxation = 1. + h * bristle_stiffness * std::abs(velocity) / friction_limit;
            const double preload = friction / relaxation;
            const double bristle_damping = h * bristle_stiffness / relaxation;
            const double coupling = transmission_stiffness * h + transmission_damping;
            const double elastic = transmission_stiffness * (position - load_position);
            const double a = motor_mass + h * (u[3] + viscous + bristle_damping + coupling);
            const double b = -h * coupling;
            const double d = load_mass + h * coupling;
            const double rhs_motor = motor_mass * velocity + h * (u[2] * (u[0] - position) + u[3] * u[1] + u[4] - elastic - preload);
            const double rhs_load = load_mass * load_velocity + h * (elastic - gravity);
            const double determinant = a * d - b * b;
            const double next_velocity = (d * rhs_motor - b * rhs_load) / determinant;
            load_velocity = (a * rhs_load - b * rhs_motor) / determinant;
            friction = preload + bristle_damping * next_velocity;
            velocity = next_velocity;
            position += h * velocity; load_position += h * load_velocity; time += h;
        }
        positions[i] = position; velocities[i] = velocity; load_positions[i] = load_position;
    }
}
