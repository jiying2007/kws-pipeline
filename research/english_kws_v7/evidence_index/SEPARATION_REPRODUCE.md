# V1279 — Causal attenuation and predicted geometry comparator

Research-only, pure synthetic ordinary phrases. The generic numeric kernels are independent of the private Audio Pipeline source. This is not an accepted wake-word model.

1. Run test_causal_mask.py with Python and NumPy in normal and -OO modes. Analysis frame 320 samples, hop 160 samples, sine window. Each finalized sample is played after a fixed 320-sample delay. Identity and suffix-prefix comparisons verify it. Never remove this delay when making wall-clock recognition decisions.
2. Run test_direction.py with Python, NumPy, Torch in normal and -OO modes. The analytic regularized two-channel inversion can take predicted delays only. Known-angle inversion and ideal ratio/PSM/true source experiments are diagnostic oracles, not deployable models.
3. Model input is 32-band log power for each microphone plus normalized complex cross spectrum. Train-normalizer statistics are fixed. Original single/dual arms have identical 16,608 parameters and differ only in availability of other-channel features. The direction head has 15,651 parameters. All are causal GRUs. Do not use per-utterance normalization or future context. Do not treat dominant speech as user intent.
4. Compile tiny_gru.c as C11 with -O0/-O2, -ffp-contract=off and -lm. Model array order is PyTorch r/z/n gate order: input weights, recurrent weights, two bias vectors, output weights, output bias, all float32. Caller owns 32 float state; reset only at stream boundaries. Input feature normalization and FFT/WOLA are outside this kernel. Host timing is kernel-only; not SSC305. Weights, normalizer, exact parity receipts and full waveform provenance are preserved privately.
5. Angle and SIR first schedule was confounded, and second schedule crossed angle/SIR but not source-relation jointly. Neither licenses promotion. Final full factorial pre-shuffled independent schedule covers every 18-cell (angle -60/0/+60 × SIR +3/+5/+10 × same/different root) 4–5 times within each source/arm, same optimizer and model budgets. Target voices disjoint from held, one interfering voice overlaps train; body families checked disjoint against restored inputs. No target material used.
6. Complete score arrays and fixed CAL/hold IDs are retained in private evidence; public aggregates are diagnostics. Use raw and reference at identical physical wall-clock cuts; no signal-dependent realignment. True-source union and best-view OR are nondeployable ceilings using old score thresholds; any eventual real multi-output arbitration needs independent global continuous FAR calibration.

References:
- [Phase-sensitive spectrum approximation](https://merl.com/publications/docs/TR2015-031.pdf).
- [DeepFilterNet](https://arxiv.org/abs/2110.05588).
- [Text-aware Speech Separation for Multi-talker Keyword Spotting](https://www.isca-archive.org/interspeech_2024/li24r_interspeech.html).
- [End-to-End Multi-Look Keyword Spotting](https://www.isca-archive.org/interspeech_2020/yu20_interspeech.pdf).
This study tests a much smaller independent real mask and direction estimator; it is not a reproduction of those papers.
