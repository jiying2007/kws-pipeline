#ifndef R1_BU_VETO_H
#define R1_BU_VETO_H

enum { R1_BU_TOKEN = 1500, R1_BU_HISTORY_MASK = 0x0f };

static inline int r1_bu_veto_step(unsigned char *history, float best, float bu)
{
    /* Limit the evidence to the current frame and three preceding frames. */
    *history = (unsigned char)(((*history << 1) | (best - bu <= 8.0f)) & R1_BU_HISTORY_MASK);
    return *history != 0;
}

#endif
