#include "r1_decay.h"

int main(void) {
    r1_decay state = {0};
    double row[80] = {10, 10, 10, 10, 10};
    r1_decay_apply(&state, row);
    if (state.peak[0] != 10 || row[0] != 10 || row[79] != 0) return 1;
    row[0] = 5;
    row[1] = 8;
    row[2] = 11;
    row[3] = -15;
    row[4] = 2;
    r1_decay_apply(&state, row);
    if (row[0] != 3 || row[1] < 7.69999 || row[1] > 7.70001 ||
        row[2] != 11 || row[3] != -15 || row[4] != 2) return 2;
    if (state.peak[0] != 9.8 || state.peak[2] != 11) return 3;
    for (int frame = 0; frame < 60; ++frame) {
        for (int i = 0; i < 80; ++i) row[i] = -15;
        r1_decay_apply(&state, row);
    }
    for (int i = 0; i < 80; ++i)
        if (row[i] != -15 || state.peak[i] != 0) return 4;
    return 0;
}
