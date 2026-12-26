source /opt/anaconda3/etc/profile.d/conda.sh 2>/dev/null || source ~/miniforge3/etc/profile.d/conda.sh
conda activate ~/sumo_rl
cd ~/sumo-rl/fair-tsc
export LIBSUMO_AS_TRACI=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2
export FAIR_TSC_DELTA_TIME=5 FAIR_TSC_NUM_SECONDS=540 FAIR_TSC_TRAIN_FLOW=high FAIR_TSC_WARMUP_SECONDS=900 FAIR_TSC_VEH_RLR=0
export FAIR_TSC_VIOL_MODEL=mixed FAIR_TSC_VIOL_VEH_EFFECT=idm
O=~/sumo-rl/outputs; K=~/sumo-rl/checkpoints; NC=$O/nc_ref_fz2n_mixed
IPPO=$(ls -td $K/ippo_4x4_nyc_real_s24_q540w_* | head -1)
python -u evaluate_split.py --ckpt $IPPO/final.pt --split val --omega-ids 40 41 42 43 44 45 46 47 48 49 --nc-dir $NC --out-dir $NC/eval_drain10 --method pi_NC --drain-max 1800 > $O/quick540_g2o/nc_drain10.txt 2>&1
