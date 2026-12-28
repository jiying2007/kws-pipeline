#ifndef KWS_PROPOSAL_BLOCK_H
#define KWS_PROPOSAL_BLOCK_H
#include <stdint.h>
#include <stddef.h>
typedef struct {int32_t start,end,role,confirm; double distance;} kws_block_event;
typedef struct {int32_t tick, best_start,best_end,best_role; unsigned block,used; double best; int active,finished;} kws_block_state;
int kws_block_init(kws_block_state *s,unsigned block);
int kws_block_push(kws_block_state *s,const double *distance,size_t ages,kws_block_event *out);
int kws_block_finish(kws_block_state *s,kws_block_event *out);
#endif
