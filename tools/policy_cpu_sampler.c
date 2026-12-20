/* Offline-only, Linux/x86-64 CPU sampling. No ptrace, device or Python calls.
 * Sample the interrupted native instruction using a thread CPU timer. The
 * handler only writes a prefaulted buffer and uses async-signal-safe syscalls.
 */
#define _GNU_SOURCE
#include <errno.h>
#include <pthread.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>

#define CAPACITY 100000
typedef struct { uint64_t wall, cpu, pc, sp, tid, role; } Sample;
static Sample *samples;
static _Atomic unsigned long count;
static pthread_mutex_t init_lock = PTHREAD_MUTEX_INITIALIZER;
static _Thread_local timer_t timer;
static _Thread_local int running;
static _Thread_local unsigned role;
static int signum;
static uint64_t clock_ns(clockid_t clock) {
    struct timespec t;
    syscall(SYS_clock_gettime, clock, &t);
    return (uint64_t)t.tv_sec*1000000000ULL+t.tv_nsec;
}
static void capture(int sig, siginfo_t *info, void *context) {
    (void)sig; (void)info;
    if (!running) return;
    int saved_errno = errno;
    unsigned long i = atomic_fetch_add_explicit(&count, 1, memory_order_relaxed);
    if (i < CAPACITY) {
        ucontext_t *uc = context;
        samples[i] = (Sample){clock_ns(CLOCK_MONOTONIC), clock_ns(CLOCK_THREAD_CPUTIME_ID),
            uc->uc_mcontext.gregs[REG_RIP], uc->uc_mcontext.gregs[REG_RSP],
            (uint64_t)syscall(SYS_gettid), role};
    }
    errno = saved_errno;
}
int sampler_start(unsigned requested_role) {
    if (running) return 0;
    pthread_mutex_lock(&init_lock);
    if (!samples) {
        samples = mmap(NULL, sizeof(Sample)*CAPACITY, PROT_READ|PROT_WRITE,
            MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        if (samples == MAP_FAILED) { samples=NULL; pthread_mutex_unlock(&init_lock); return -errno; }
        madvise(samples, sizeof(Sample)*CAPACITY, MADV_NOHUGEPAGE);
        volatile char *p = (volatile char *)samples;
        for (unsigned long i=0; i<sizeof(Sample)*CAPACITY; i+=4096) p[i]=0;
        struct sigaction action = {0};
        action.sa_sigaction=capture; action.sa_flags=SA_SIGINFO|SA_RESTART;
        sigemptyset(&action.sa_mask); signum=SIGRTMIN+6;
        if (sigaction(signum, &action, NULL)) { pthread_mutex_unlock(&init_lock); return -errno; }
    }
    pthread_mutex_unlock(&init_lock);
    struct sigevent event = {0};
    event.sigev_notify=SIGEV_THREAD_ID; event.sigev_signo=signum;
    event._sigev_un._tid=syscall(SYS_gettid);
    if (timer_create(CLOCK_THREAD_CPUTIME_ID, &event, &timer)) return -errno;
    role=requested_role; running=1;
    struct itimerspec interval = {{0,2000000},{0,2000000}};
    if (timer_settime(timer, 0, &interval, NULL)) { running=0; timer_delete(timer); return -errno; }
    return 0;
}
void sampler_stop(void) {
    if (!running) return;
    sigset_t mask, previous;
    sigemptyset(&mask); sigaddset(&mask,signum);
    pthread_sigmask(SIG_BLOCK,&mask,&previous);
    timer_delete(timer); running=0;
    struct timespec zero = {0,0};
    while (sigtimedwait(&mask,NULL,&zero)>=0) {}
    pthread_sigmask(SIG_SETMASK,&previous,NULL);
}
unsigned long sampler_count(void) { unsigned long n=atomic_load(&count); return n<CAPACITY?n:CAPACITY; }
void *sampler_data(void) { return samples; }
