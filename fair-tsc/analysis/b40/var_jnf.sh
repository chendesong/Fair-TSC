# Jinan 3 x 4 (CoLight), full flow (12-29): the data as they are (6295 veh/h, no thinning), one flow level; no cycle (as var_free.sh).
#   scenarios: nets/3x4grid/jinan_full (nets/generate_routes_colight_city.py --city jinan_full --ped-ratio 1.3); pedestrians = 1.3 x vehicles
#   replaces the thinned run b40_jn (1/3 and 1/6 of the flow)
#   reward coefficients: those of b40_free (coefs.env copied), no calibration on this city
export FAIR_TSC_CONTROL_MODE=acyclic
export FAIR_TSC_NET_FILE=~/sumo-rl/nets/3x4grid/3x4_ped_yellow.net.xml
export FAIR_TSC_MANIFEST=~/sumo-rl/nets/3x4grid/jinan_full/manifest.csv
QDIR=${QDIR:-~/sumo-rl/outputs/b40_jnf}; TAGBASE=${TAGBASE:-b40jnf}
