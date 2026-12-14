/* SPDX-License-Identifier: Apache-2.0 */
#include "r1_bound.h"
#include <math.h>
#include <stdlib.h>

static void check(double x) {
    if (!isfinite(x)) return;
    double error = fabs(x);
    if (r1_error_up(error) != nextafter(error, INFINITY)) abort();
    if (x == DBL_MAX) return; /* production falls back to scan_all */
    double upper = nextafter(x, INFINITY);
    double best[] = {-INFINITY, -0.0, 0.0, x, nextafter(x, -INFINITY), upper, DBL_MAX};
    for (unsigned i = 0; i < sizeof best / sizeof best[0]; ++i)
        if (r1_skip_row(x, best[i]) != (upper <= best[i])) abort();
}

int main(void) {
    double edges[] = {0, nextafter(0.0, 1.0), nextafter(DBL_MIN, 0.0),
                      DBL_MIN, 1e-6, 1, nextafter(DBL_MAX, 0.0), DBL_MAX};
    for (unsigned i = 0; i < sizeof edges / sizeof edges[0]; ++i) {
        check(edges[i]);
        check(-edges[i]);
    }
    uint64_t bits = 17;
    for (unsigned i = 0; i < 200000; ++i) {
        bits = bits * UINT64_C(6364136223846793005) + 1;
        double x;
        memcpy(&x, &bits, sizeof x);
        check(x);
    }
    return 0;
}
