#include <assert.h>
#include "pcm_ctc.h"

static unsigned step(r5_decoder *d, int tok) {
    float logits[5] = {0};
    if (tok >= 0) logits[tok] = 10;
    else logits[1] = 0.1f;
    return r5_accept(d, logits);
}

int main(void) {
    r5_pcm p;
    r5_reset(&p);
    for (int i=0; i<719; ++i) assert(!r5_push(&p, i));
    assert(p.pending == 1 && r5_push(&p, 0) == 1);
    assert(r5_push(&p, 0) < 0);
    r5_reset(&p);
    assert(!p.pending && !p.frontend.fill && !p.decoder.frame);
    r5_decoder *d = &p.decoder;
    int tokens[] = {1,1,0,2,3,4,3,4,3,4};
    for (int i=0; i<10; i++)
        assert(step(d, tokens[i]) == (i==5 ? 1u : i==7 ? 2u : 0u));
    for (int i=0; i<46; i++) step(d, 0);
    assert(!step(d, 3) && step(d, 4) == 2);
    r5_reset(&p);
    step(d, 1);
    for (int i=0; i<147; i++) step(d, 0);
    step(d, 2);
    step(d, 3);
    assert(step(d, 4) == 0);
    r5_reset(&p);
    step(d, -1);
    step(d, 2);
    step(d, 3);
    assert(step(d, 4) == 0);
    return 0;
}
