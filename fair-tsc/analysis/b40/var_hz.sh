# Second city (12-27): Hangzhou 4 x 4 (CoLight), no cycle (as var_free.sh), same abstract 4 x 4 network as the New York scenarios.
#   scenarios: nets/4x4grid/hangzhou_split (nets/generate_routes_colight_city.py); pedestrians = 1.3 x vehicles (same ratio as the New York scenarios; rerun 12-28, the 0.6 run was deleted, its summary tables are in outputs/b40_p06_summary)
#   reward coefficients: those of b40_free (coefs.env copied), no calibration on this city
export FAIR_TSC_CONTROL_MODE=acyclic
export FAIR_TSC_MANIFEST=~/sumo-rl/nets/4x4grid/hangzhou_split/manifest.csv
QDIR=${QDIR:-~/sumo-rl/outputs/b40_hz}; TAGBASE=${TAGBASE:-b40hz}
