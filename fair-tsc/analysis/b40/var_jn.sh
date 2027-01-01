# Third city (12-27): Jinan 3 x 4 (CoLight), 12 intersections, no cycle (as var_free.sh), abstract 3 x 4 network (150 m links, 2 lanes).
#   scenarios: nets/3x4grid/jinan_split (nets/generate_routes_colight_city.py); pedestrians = 1.3 x vehicles (same ratio as the New York scenarios; rerun 12-28, the 0.6 run was deleted, its summary tables are in outputs/b40_p06_summary)
#   network: nets/3x4grid/3x4_ped_yellow.net.xml = 3x4.net.xml with the 5 s yellow steps of 4x4_ped_yellow.net.xml
#   reward coefficients: those of b40_free (coefs.env copied), no calibration on this city
export FAIR_TSC_CONTROL_MODE=acyclic
export FAIR_TSC_NET_FILE=~/sumo-rl/nets/3x4grid/3x4_ped_yellow.net.xml
export FAIR_TSC_MANIFEST=~/sumo-rl/nets/3x4grid/jinan_split/manifest.csv
QDIR=${QDIR:-~/sumo-rl/outputs/b40_jn}; TAGBASE=${TAGBASE:-b40jn}
