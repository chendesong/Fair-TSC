# Common settings of the 12-25 rerun (sourced).
#   training set: all 40 training scenarios (high + low flow);  no pi_NC: MAPPO is the efficiency reference
#   no violations of any kind in training: pedestrian violations off, vehicle red-light running off
#   reward of every policy: -COEF_UTIL * sum of the current waiting times (- c * P); a vehicle counts as 1.5 persons
#   COEF_UTIL is a fixed reward scale (the value of the 12-24 rerun), not calibrated again
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=all FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=0
export FAIR_TSC_VIOLATIONS=0 FAIR_TSC_WAIT_VEH_W=1.5 FAIR_TSC_SUFF_PED_LINE=60 FAIR_TSC_SUFF_VEH_LINE=60
unset FAIR_TSC_NC_DIR
[ -z "$VAR" ] || source ~/sumo-rl/fair-tsc/analysis/b40/var_$VAR.sh || exit 1
O=~/sumo-rl/outputs; K=~/sumo-rl/checkpoints; Q=${QDIR:-$O/quick540_b40}; T=${TAGBASE:-b40}; COEF_UTIL=0.0216848
mkdir -p $Q
python -c "import config as C; assert not C.VIOLATIONS_ENABLED and not C.VEH_RLR and C.WAIT_VEH_W == 1.5 and C.TRAIN_FLOW == 'all' and C.SUFF_PED_LINE == 60 and C.SUFF_VEH_LINE == 60 and not C.NC_DIR" || { echo "settings check failed"; exit 1; }
