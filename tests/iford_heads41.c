/* Compile with generated training weights and -fPIC -shared. */
#define IFORD_GATE41
#define IFORD_GATE40
#define IFORD_GATE39
#define IFORD_GATE38
#define IFORD_JOINT37
#include "../integration/iford/word35.h"

int posterior41(const float *logits, unsigned n, float *result) {
    return h41_secondary(logits,n,result);
}

/* Feed accepted base events back into the existing echo guard. */
void trace41(const float *scores, unsigned n, const unsigned *mean, const unsigned *accepted,
             unsigned *masks, unsigned *sources, float *peak) {
    word35_state s={0};
    size_t staged=0;
    for (unsigned i=0;i<n;i++) {
        unsigned word=word35_step(&s,scores+18*i,peak+i);
        unsigned other=h41_schedule(&s.heads,i,mean[i],word || s.word,&staged);
        if (word && accepted[i]==word) gate38_accepted(&s,word);
        masks[i]=word ? word : other;
        sources[i]=s.heads.source;
    }
}
