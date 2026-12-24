# Common settings of the 12-24 rerun (sourced): violation-free training, a vehicle counts as 1.5 persons in every waiting-time term,
# bounded sacrifice on the waiting-time sum.  Reward of every policy: -COEF_util * sum of the current waiting times (- c * P).
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=high FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=1
export FAIR_TSC_VIOLATIONS=0 FAIR_TSC_WAIT_VEH_W=1.5 FAIR_TSC_GRID_SAC_BASIS=wait
O=~/sumo-rl/outputs; K=~/sumo-rl/checkpoints; Q=${QDIR:-$O/quick540_w15}; NC=${NCDIR:-$O/nc_ref_w15}
python -c "import config as C; assert not C.VIOLATIONS_ENABLED and C.WAIT_VEH_W == 1.5 and C.GRID_SAC_BASIS == 'wait'" || { echo "settings check failed"; exit 1; }
