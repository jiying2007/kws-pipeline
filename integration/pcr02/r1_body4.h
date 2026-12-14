/* SPDX-License-Identifier: Apache-2.0
 * Original R1 block4 body weights, four independent binary64 accumulators.
 * A single output always consumes input indices in ascending order. */
static int r1_body4(const double *x, double *y, const float *w, const float *b,
                    int ni, int no) {
    if (ni <= 0 || ni > 400 || no <= 0 || no > 250) return -1;
#ifdef PCR02_R1_SPARSE
    /* The only 250-input calls in the pinned network directly follow ReLU.
     * Index once per activation vector, never once per output channel. */
    unsigned short indices[250];
    int count = 0;
    if (ni == 250) {
        for (int i = 0; i < ni; ++i)
            if (x[i] != 0.0) indices[count++] = (unsigned short)i;
    }
#endif
    int o = 0;
    for (; o + 4 <= no; o += 4) {
        const float *r0 = w + o * ni;
        const float *r1 = r0 + ni;
        const float *r2 = r1 + ni;
        const float *r3 = r2 + ni;
        double a0 = 0, a1 = 0, a2 = 0, a3 = 0;
#ifdef PCR02_R1_SPARSE
        if (ni == 250) {
            for (int k = 0; k < count; ++k) {
                unsigned i = indices[k];
                double v = x[i];
                a0 += v * r0[i];
                a1 += v * r1[i];
                a2 += v * r2[i];
                a3 += v * r3[i];
            }
        } else
#endif
        {
            for (int i = 0; i < ni; ++i) {
                double v = x[i];
                a0 += v * r0[i];
                a1 += v * r1[i];
                a2 += v * r2[i];
                a3 += v * r3[i];
            }
        }
        y[o]     = a0 + (b ? b[o]     : 0.0);
        y[o + 1] = a1 + (b ? b[o + 1] : 0.0);
        y[o + 2] = a2 + (b ? b[o + 2] : 0.0);
        y[o + 3] = a3 + (b ? b[o + 3] : 0.0);
    }
    if (o < no) affine(x, y + o, w + o * ni, b ? b + o : NULL, ni, no - o);
#ifdef PCR02_R1_AUDIT
    double original[250];
    affine(x, original, w, b, ni, no);
    if (memcmp(y, original, (size_t)no * sizeof(double))) return -1;
#endif
    return 0;
}
