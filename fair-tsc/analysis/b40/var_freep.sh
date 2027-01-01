# Variant of the 12-25 rerun (12-27): no cycle (as var_free.sh) + pedestrian demand of the low-flow column halved.
#   scenarios: nets/4x4grid/real_split_p65 (make_split_pedscale.py): vehicles identical to real_split, pedestrians of the
#   x0 = 4 blocks x 0.5 (0.65 pedestrians per vehicle); high-flow column unchanged
#   reward coefficients: those of b40_free (coefs.env copied), so the reward functions are the same as in the main no-cycle runs
export FAIR_TSC_CONTROL_MODE=acyclic
export FAIR_TSC_MANIFEST=~/sumo-rl/nets/4x4grid/real_split_p65/manifest.csv
QDIR=${QDIR:-~/sumo-rl/outputs/b40_freep}; TAGBASE=${TAGBASE:-b40freep}
