/* Verify the rescue/primary handoff at exact 40 ms boundaries. */
#include <assert.h>
#define IFORD_GATE38
#define IFORD_JOINT37
#include "../integration/iford/word35.h"

static float after_rescue(unsigned next, unsigned gap, unsigned accepted) {
    word35_state s = {.weak=1, .due=6, .frame=14};
    if (accepted) gate38_accepted(&s,2);
    float quiet[18]={0}, speech[18]={0}, peak=0;
    quiet[0]=quiet[9]=8.f;
    speech[next]=speech[9+next]=8.f;
    for (unsigned i=1;i<gap;++i)
        assert(!word35_step(&s,quiet,&peak));
    assert(!word35_step(&s,speech,&peak));
    for (unsigned i=1;i<6;++i)
        assert(!word35_step(&s,quiet,&peak));
    assert(word35_step(&s,quiet,&peak)==next);
    return peak;
}

int main(void) {
#ifdef IFORD_GATE39
    word35_state input={0};
    unsigned sum=0;
    gate_input(&input,INT16_MIN,&sum);
    gate_input(&input,INT16_MAX,&sum);
    gate_input(&input,-123,&sum);
    assert(sum==65658 && input.input_peak==32768 && input.input_clips==2);
#endif
    /* The due time is six blocks after onset. No lockout, even at 280 ms. */
    assert(after_rescue(2,1,1)<0);
    assert(after_rescue(2,19,1)<0);
    assert(after_rescue(2,RECHECK_BLOCKS-6,1)<0);
    assert(after_rescue(2,RECHECK_BLOCKS-5,1)>.99f);
    assert(after_rescue(1,1,1)>.99f);
    assert(after_rescue(2,1,0)>.99f);
    return 0;
}
