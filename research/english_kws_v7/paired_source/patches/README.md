# E1 checked native input overlay

This patch is the actual overlay used to build the 2026-12-09 E1 C++ runtime.
It is a new build identity; it does not impersonate a historical binary or the
unavailable historical token-plan patch.

Apply in this order to a clean `bluryar/VoxCPM.cpp` checkout:

1. Checkout upstream commit `e5b89534e379c79b923c9969b79c3858d140bedb`.
2. Apply `research/voxcpm-v7-input-probe/research-input.patch` from `kws-data`
   commit `d8375ba0d3d20cdacd78d02f1a9eef98636ad750`; SHA-256
   `b94a381228b2da32a436ef69deb645436c882e15b1976451b3e2841a69e1e6f5`.
3. Apply `research/voxcpm-v7-input-probe/native-acquisition.patch` from the same
   data commit; SHA-256
   `df90c07f8ee6c59bf82c628ea1c2185f1672f5f9ef16e1121ed31d123da6ef5b`.
4. Apply the accompanying `e1-checked-token-plan.patch`; SHA-256
   `d5ba7f75b82cd34760dcb7475cfc3af440259c2119d3cd2e1ea8b5a7e8cc2b0b`.

The resulting `examples/voxcpm_tts.cpp` used for this study has SHA-256
`5eccb7dc16f6c360354c0c4031123ed04a84e04b463352fd2f681d664b585e73`.
The actual CPU executable built in this environment has SHA-256
`45e2c46f37924b26428150e6f4dfdb7b9e0c67c8caf5d3b8833103359c1b4e88`.
Rebuilding in another environment can change the binary hash and requires a new
registered runtime; do not substitute that binary into an already frozen plan.

The overlay checks the real target and conditioning IDs before prompt audio
encoding and again against actual prefill arrays. Journal mode permits a fixed
positive frame cap only with a checked token plan, preserves natural stop, and
rejects ignored stop and extra profile/comparison forwards. It emits
`V7_TOKEN_INPUT` and embeds it in `V7_NATIVE`; E1's verifier reparses these native
records and binds the original mother PCM, model, binary, source, seed and cap.

This establishes native request custody, not correct pronunciation, independent
observer agreement, human ground truth or formal training/promotion authority.
