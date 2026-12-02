# Frozen source design/count contract

These three files are unmodified copies of kws-data's final-IPA source contract.
Their complete raw hashes are pinned by `english_kws_v7_r13_bridge.py`.

The bridge compiles only `normalized`, `registered_strings`,
`validated_design` and `gates` from their parsed syntax trees. It does not
import either old module or execute their scoring, calibration or release
entry points. This retains the original 8/22/32/96 experimental design and
count thresholds while the registered R13 code performs all acoustic scoring.
