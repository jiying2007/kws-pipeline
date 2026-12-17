#ifndef IFORD_REPLAY_CLOCK_H
#define IFORD_REPLAY_CLOCK_H
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#ifndef IFORD_SHARED_CHANNEL
static int app_stat = -1;

/* Hold the original procfs object across replay. A new PID must not replace it. */
static int app_alive(void) {
    if (app_stat < 0) return 1;
    char buf[128];
    ssize_t n;
    do n = pread(app_stat, buf, sizeof buf - 1, 0);
    while (n < 0 && errno == EINTR);
    if (n <= 0) return 0;
    buf[n] = 0;
    const char *comm = strchr(buf, ' ');
    const char expected[] = " (prog_pcr02) ";
    if (!comm || strncmp(comm, expected, sizeof expected - 1)) return 0;
    char status = comm[sizeof expected - 1];
    return status == 'R' || status == 'S' || status == 'D';
}
#endif
_Static_assert(sizeof(float) == 4 && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "LE FP32 required");

static uint64_t nanos(clockid_t clock_id) {
    struct timespec ts;
    if (clock_gettime(clock_id, &ts) != 0) return 0;
    return (uint64_t)ts.tv_sec * 1000000000 + ts.tv_nsec;
}
#endif
