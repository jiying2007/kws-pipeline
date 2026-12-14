/* Noncommercial research. Compact scores: blank, NI, HAO, XIAO, WO. */
#ifndef PCR02_R1_XIAO_H
#define PCR02_R1_XIAO_H
static inline double r1_xiao_adjust(const double *y, double other, double sum) {
#if defined(PCR02_SUPPORT_XIAO) || defined(PCR02_XIAO_SDK)
    if (sum > 0 && other > y[3]+sum && y[3]+sum >= y[0]-2 && other > y[0])
        sum *= 3;
#endif
    if (y[4] > y[0] && y[4] > y[1] && y[4] > y[2] && y[4] > y[3] &&
        y[4] > other && y[3] + sum >= y[4]) return 0;
    return sum;
}
#endif
