#!/bin/bash
# Zero-shot check (12-27): New York policies (seed 24, episode 3000) on the Hangzhou test scenarios, no violations.
source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl; cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=all FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=0
export FAIR_TSC_VIOL_VEH_EFFECT=idm FAIR_TSC_WAIT_VEH_W=1.5 FAIR_TSC_SUFF_PED_LINE=60 FAIR_TSC_SUFF_VEH_LINE=60 FAIR_TSC_VIOLATIONS=0
source analysis/b40/var_hz.sh
QT=~/sumo-rl/outputs/b40_hz_zeroshot; K=~/sumo-rl/checkpoints; mkdir -p $QT/logs
for p in gutilperson:gutilperson_4x4_nyc_real_s24_b40free_20261225_1343 gptotperson_q0:gptotperson_4x4_nyc_real_s24_b40freeq0_20261226_2035 lwptotperson_p200:lwptotperson_4x4_nyc_real_s24_b40freep200_20261227_1145; do
  n=${p%%:*}; d=$K/${p##*:}
  python -u evaluate_split.py --ckpt $d/ep_3000.pt --split test --out-dir $QT/test/m0/${n}_s24/drain_ep3000 --drain-max 1800 --method $n --train-seed 24 > $QT/logs/test_m0_$n.txt 2>&1 &
done; wait; touch $QT/DONE
