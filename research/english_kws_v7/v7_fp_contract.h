#ifndef EN_V7_FP_CONTRACT_H
#define EN_V7_FP_CONTRACT_H

/* Also enforce this for firmware builds that compile individual sources. */
#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__ > 0)
#error "V7 numeric contract prohibits -ffast-math and -ffinite-math-only"
#endif

#endif
