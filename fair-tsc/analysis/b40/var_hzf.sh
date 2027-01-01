# Hangzhou 4 x 4 (CoLight), full flow (12-29): the data as they are (2983 veh/h, no thinning), one flow level; no cycle (as var_free.sh).
#   scenarios: nets/4x4grid/hangzhou_full (nets/generate_routes_colight_city.py --city hangzhou_full --ped-ratio 1.3); pedestrians = 1.3 x vehicles
#   replaces the thinned run b40_hz (2/3 and 1/3 of the flow), where no intersection was near saturation
#   reward coefficients: those of b40_free (coefs.env copied), no calibration on this city
export FAIR_TSC_CONTROL_MODE=acyclic
export FAIR_TSC_MANIFEST=~/sumo-rl/nets/4x4grid/hangzhou_full/manifest.csv
QDIR=${QDIR:-~/sumo-rl/outputs/b40_hzf}; TAGBASE=${TAGBASE:-b40hzf}
