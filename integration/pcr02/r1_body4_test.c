/* Standalone test of row tails, optional bias, and sparse zero handling. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <math.h>

static void affine(const double *x, double *y, const float *w, const float *b, int ni, int no) {
    for (int row = 0; row < no; ++row) {
        double sum = 0;
        for (int i = 0; i < ni; ++i) sum += x[i] * (double)w[row * ni + i];
        y[row] = sum + (b ? (double)b[row] : 0.0);
    }
}
#ifdef PCR02_TEST_F32
#include "r1_body_f32.h"
#else
#include "r1_body4.h"
#endif

static float weights[400 * 250], bias[250];
static double x[400], y[251], expected[251];
static uint32_t seed = 17;

static double value(void) {
    seed = seed * UINT32_C(1664525) + UINT32_C(1013904223);
    return ((double)seed / 4294967296.0 - 0.5) * 7.1;
}

int main(void) {
#ifdef PCR02_TEST_F32
    /* Round product before cancellation. Fused accumulation gives -2^-46. */
    x[0] = 1;
    x[4] = 1 + 0x1p-23;
    weights[0] = -1;
    weights[4] = 1 - 0x1p-23f;
    if (r1_select_body(1, x, y, weights, NULL, 8, 4) || y[0] != 0) return 1;
    x[0] = weights[0] = 0;
    x[4] = FLT_MIN;
    weights[4] = 0.25f;
    if (r1_select_body(1, x, y, weights, NULL, 6, 4) || y[0] != 0x1p-128) return 1;
    x[4] = weights[4] = 0;
    x[0] = x[1] = 1;
    weights[0] = 0x1.000002p-126f;
    weights[1] = -FLT_MIN;
    if (r1_select_body(1, x, y, weights, NULL, 4, 4) || y[0] != 0x1p-149) return 1;
#endif
    const int shapes[][2] = {{400,140}, {140,250}, {250,128}, {128,250},
                             {250,140}, {250,1}, {250,3}, {250,7}, {1,5},
                             {2,4}, {3,7}, {4,4}, {5,6}, {7,8}, {399,9},
                             {250,8}, {250,9}, {250,15}, {250,249}};
    for (unsigned s = 0; s < sizeof(shapes) / sizeof(shapes[0]); ++s) {
        int ni = shapes[s][0], no = shapes[s][1];
        for (int i = 0; i < ni * no; ++i) weights[i] = (float)value();
        for (int i = 0; i < no; ++i) bias[i] = (float)value();
        for (int mode = 0; mode < 7; ++mode) {
            for (int i = 0; i < ni; ++i) {
                double v = value();
                if (mode == 1) v = i % 2 ? 0.0 : -0.0;
                if (mode == 2 && v < 0) v = 0;
                if (mode == 3 && i != ni - 1) v = 0;
                if (mode == 4) v = ldexp(v, i % 2 ? -300 : 300);
                if (mode == 5 && (i/4)%2) v = 0;
                if (mode == 6 && i != 244 && i != 247 && i != 248) v = -0.0;
                x[i] = v;
            }
            for (int use_bias = 0; use_bias <= 1; ++use_bias) {
                const float *b = use_bias ? bias : NULL;
                expected[no] = y[no] = 101.0;
                affine(x, expected, weights, b, ni, no);
#ifdef PCR02_TEST_F32
                int rc = r1_select_body(1, x, y, weights, b, ni, no);
                if (rc != (mode == 4 ? -1 : 0) || y[no] != 101.0) return 1;
                if (mode != 4) {
                    for (int row = 0; row < no; ++row) {
                        float s[4] = {0};
                        for (int i = 0; i < ni; ++i)
                            s[i%4] += (float)x[i] * weights[row*ni+i];
                        double ref = (double)((s[0]+s[1])+(s[2]+s[3])) + (b ? b[row] : 0.0);
                        if (memcmp(&y[row], &ref, sizeof(ref))) return 1;
                    }
                }
                if (r1_select_body(0, x, y, weights, b, ni, no) ||
#else
                if (r1_body4(x, y, weights, b, ni, no) ||
#endif
                    memcmp(expected, y, (size_t)(no + 1) * sizeof(*y))) {
                    fprintf(stderr, "shape=%dx%d mode=%d bias=%d\n", ni, no, mode, use_bias);
                    return 1;
                }
            }
        }
    }
    return 0;
}
