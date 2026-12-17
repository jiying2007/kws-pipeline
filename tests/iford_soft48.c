#include "../integration/iford/soft48.h"
#include <stddef.h>

void replay48(size_t chunks, const float q[][10][5], float out[][2]) {
    float state[2][3]={{0}};
    for (size_t i=0;i<chunks;i++) step48(state,q[i],out[i]);
}
