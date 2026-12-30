#ifndef KWS_EPISODE_REARM_H
#define KWS_EPISODE_REARM_H
#include <stddef.h>
#include <stdint.h>
#define KWS_ARM_MAX 32
typedef struct {uint8_t armed[KWS_ARM_MAX], lows[KWS_ARM_MAX];uint64_t last,period;uint8_t started,n,required,global;} kws_arm_state;
enum {KWS_ARM_LOW=0,KWS_ARM_HELD=1,KWS_ARM_LOSER=2,KWS_ARM_WIN=3};
int kws_arm_init(kws_arm_state *s,size_t n,unsigned required,uint64_t period,int group);
int kws_arm_step(kws_arm_state *s,uint64_t clock,const double *margins,uint8_t *classification,int *winner);
size_t kws_arm_bytes(void);
#endif
