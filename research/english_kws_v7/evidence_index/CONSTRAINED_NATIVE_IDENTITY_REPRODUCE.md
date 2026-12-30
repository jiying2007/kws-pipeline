# Reproduce projected solver and native full-rank residual
In the isolated native_constraints source folder, with PyTorch:
    python test_projected.py
    python -O test_projected.py
    python -OO test_projected.py
    python test_affine_projected.py
    python -O test_affine_projected.py
    python -OO test_affine_projected.py
project_two validates homogeneous negative descent halfspaces. project_affine enumerates up to three independent active sets, numerical primal/dual checks; None is not a global infeasibility claim. The full nonblank residual preserves base blank log probability by same logsumexp decomposition as V1301. Radius control and actual full selected TRAIN nonlinear feasibility decide acceptance, not merely first-order directions. The slack solver is a post-stall correction, no held CHECK tuning. Risk aggregates over chosen native variants and selected TRAIN panel, not every native pronunciation, all negative data or runtime FAR.
Private archive retains actual three weights, training histories/guards, same cached native-feature identity, adapted posterior traces and exact callback replay. Baseline original fixed V1295 CAL primary, optional own CAL sensitivity; all callback false events counted. No target audio, no additional native teacher calls, no product deployment.
