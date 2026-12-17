/* Standalone differential test for the in-process primary. */
#define IFORD_GATE55
#include "../integration/iford/word35.h"

int decisions55(const float *frames, int count, int *result) {
    word35_state state = {0};
    for (int i=0;i<count;i++) {
        float value = 0.f;
        unsigned k=pair55(&state,frames+11*i,&value);
        if (k && (uint64_t)i>=state.ready) {
            state.ready=(uint64_t)i+30;
            result[i]=(int)k;
        } else {
            result[i]=0;
        }
    }
    return 0;
}
