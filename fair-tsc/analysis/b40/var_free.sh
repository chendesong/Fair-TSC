# Variant of the 12-25 rerun: no cycle (sourced by env_b40.sh / eval_b40.sh when VAR=free).
#   every 5 s each intersection chooses the next green phase (NS / EW / PED); minimum green 5 s (PED 15 s), clearance 5 s; no maximum green
#   the warm-up is the same fixed 90 s plan as in the main runs
export FAIR_TSC_CONTROL_MODE=acyclic
QDIR=${QDIR:-~/sumo-rl/outputs/b40_free}; TAGBASE=${TAGBASE:-b40free}
