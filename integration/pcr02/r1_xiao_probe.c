/* Research only. Do not add the residual to the SDK or installed replay. */
#define main replay_main
#ifdef PCR02_STALL_CAP
#include "paced.c"
#else
#include "replay.c"
#endif
#undef main
#include "xiao.inc"
#ifdef PCR02_KEEP_WO
#include "r1_xiao.h"
#endif

_Static_assert(sizeof(double) == 8 && sizeof(xiao_data) == 282 * 8, "Expected two FP64 rows");
static double row[141];
static unsigned long long projections;

void r1_study(const double *x, double *y, double other) {
    double sum = row[140];
    for (unsigned i = 0; i < 140; ++i) sum += row[i] * x[i];
#ifdef PCR02_KEEP_WO
    sum = r1_xiao_adjust(y, other, sum);
#else
    (void)other;
#endif
    y[3] += sum;
    ++projections;
}

int main(int argc, char **argv) {
    const unsigned one = 1;
    if (*(const unsigned char *)&one != 1) return 2;
    memcpy(row, xiao_data, sizeof row);
    for (size_t i = sizeof row; i < sizeof xiao_data; ++i)
        if (xiao_data[i]) return 2;
    int rc = replay_main(argc, argv);
#ifdef PCR02_STALL_CAP
    if (argc == 2 && !strcmp(argv[1], "--self-test")) return rc;
    if (rc && rc != 3) return rc;
#else
    if (rc) return rc;
#endif
#ifdef PCR02_SUPPORT_XIAO
    fprintf(stderr, "XIAO_PROBE_SUPPORT 3\n");
#endif
#ifdef PCR02_KEEP_WO
    fprintf(stderr, "XIAO_PROBE_KEEP_WO 1\n");
#endif
    fprintf(stderr, "XIAO_PROBE %s %llu\n", xiao_sha, projections);
    return projections && !ferror(stderr) ? rc : 2;
}
