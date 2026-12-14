#include "r1_noise_floor.h"
#include <string.h>

int main(void) {
    r1_noise_floor s = {0};
    double row[80], ref[80];
    for (unsigned i = 0; i < 80; ++i) ref[i] = 22;
    ref[0] = 18;
    ref[1] = 19;
    for (unsigned k = 0; k < 10; ++k) {
        memcpy(row, ref, sizeof row);
        r1_noise_apply(&s, row);
        if (memcmp(row, ref, sizeof row)) return 1;
    }
    row[2] = 25;
    row[3] = 24;
    r1_noise_apply(&s, row);
    if (row[0] != 18 || row[1] != 19 - 1.0/3 || row[2] != 25 || row[3] != 24 - 1.0/3 ||
        row[15] != 21 || memcmp(row+16, ref+16, 64*sizeof(double))) return 2;
    for (unsigned i = 0; i < 80; ++i) row[i] = -15;
    r1_noise_apply(&s, row);
    if (s.warm || row[1] != -15) return 3;
    memcpy(row, ref, sizeof row);
    r1_noise_apply(&s, row);
    if (s.warm != 1 || memcmp(row, ref, sizeof row) || s.estimate[2] != 22) return 4;
    return 0;
}
