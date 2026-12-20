/* Offline feedback ABI fixture. No serial, CAN, device SDK, or device handles. */
#define _POSIX_C_SOURCE 200809L
#include <stdint.h>
#include <stdatomic.h>
#include <time.h>

typedef struct {
    int32_t has_value;
    uint8_t can_id;
    uint32_t arbitration_id;
    uint8_t status_code;
    float pos, vel, torq, t_mos, t_rotor;
} State;
typedef struct { uint64_t update_sequence, decoded_age_ns; } Provenance;
typedef struct {
    uint32_t status, count;
    uint64_t requested_mask, request_error_mask, fresh_mask, elapsed_ns, capture_offset_ns;
} Batch;
static _Atomic int phase;
static uint64_t entered, left, sequence;
static unsigned before_us, native_us = 2400, after_us;
static int missing;
static float positions[7], velocities[7];
static uint64_t now_ns(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return (uint64_t)t.tv_sec * 1000000000ULL + t.tv_nsec;
}
static void pause_us(unsigned us) {
    if (!us) return;
    struct timespec t = {us / 1000000, (us % 1000000) * 1000};
    while (nanosleep(&t, &t)) {}
}
void fixture_configure(unsigned before, unsigned native, unsigned after, int absent) {
    before_us = before; native_us = native; after_us = after; missing = absent;
    for (unsigned j=0; j<7; ++j) { positions[j]=.01f*j; velocities[j]=0; }
    atomic_store(&phase, 0);
}
void fixture_set_state(const float *q, const float *v) {
    for (unsigned j=0; j<7; ++j) { positions[j]=q[j]; velocities[j]=v[j]; }
}
int fixture_phase(void) { return atomic_load(&phase); }
void fixture_hold_for_us(unsigned us) { pause_us(us); }
uint64_t fixture_enter_ns(void) { return entered; }
uint64_t fixture_leave_ns(void) { return left; }
const char *motor_abi_capabilities_json(void) {
    return "{\"features\":{\"damiao_feedback_batch_v1\":{"
        "\"decoder_sequence\":true,\"common_snapshot_cutoff\":true,"
        "\"hardware_sample_timestamp\":false,\"capture_offset_relative_to_ffi_start\":true,"
        "\"state_size_bytes\":36,\"provenance_size_bytes\":16,\"batch_size_bytes\":48}}}";
}
int32_t motor_controller_read_damiao_feedback_v1(void *unused, const uint16_t *ids,
    uint32_t n, uint32_t timeout, uint32_t skew, State *states, Provenance *p, Batch *b) {
    (void)unused; (void)timeout; (void)skew;
    pause_us(before_us);
    entered = now_ns(); atomic_store(&phase, 1);
    pause_us(native_us);
    ++sequence;
    for (unsigned j = 0; j < n; ++j) {
        states[j] = (State){.has_value=1, .can_id=ids[j], .status_code=1,
            .pos=positions[j], .vel=velocities[j], .t_mos=30, .t_rotor=31};
        p[j] = (Provenance){sequence, (n-j)*100000};
    }
    *b = (Batch){.count=n, .requested_mask=(1ULL<<n)-1, .fresh_mask=(1ULL<<n)-1};
    if (missing) {
        if (missing == 1) states[n-1].has_value=0;
        b->status=1; b->fresh_mask>>=1;
    }
    left = now_ns(); b->elapsed_ns=left-entered; b->capture_offset_ns=b->elapsed_ns;
    atomic_store(&phase, 2);
    pause_us(after_us);
    return 0;
}
