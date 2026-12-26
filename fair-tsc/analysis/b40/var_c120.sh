# Variant of the 12-25 rerun: fixed cycle of 120 s instead of 90 s (sourced by env_b40.sh / eval_b40.sh when VAR=c120).
#   a cycle must divide the control window and the warm-up: window 600 s (5 cycles) instead of 540 s, warm-up 960 s (8 cycles) instead of 900 s
#   warm-up plan scaled with the cycle: green NS 42 / EW 35 / PED 28 s (90 s plan: 30 / 25 / 20 s)
export FAIR_TSC_CYCLE_LENGTH=120 FAIR_TSC_NUM_SECONDS=600 FAIR_TSC_WARMUP_SECONDS=960 FAIR_TSC_WARMUP_GREEN_NS=42 FAIR_TSC_WARMUP_GREEN_EW=35
QDIR=${QDIR:-~/sumo-rl/outputs/b40_c120}; TAGBASE=${TAGBASE:-b40c120}; STEPS=${STEPS:-360000}
