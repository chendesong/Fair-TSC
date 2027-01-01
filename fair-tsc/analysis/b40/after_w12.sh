#!/bin/bash
# 12-31: for the two runs trained with vehicle = 1.2 persons (train_x31.sh, kinds w12q / w12sen): wait for the training on this host,
# write the manifest as train_x31.sh would, then evaluate with vehicle = 1.2 persons (eval_*_w12.sh) instead of 1.5.
# usage: VAR=free bash after_w12.sh
source ~/sumo-rl/fair-tsc/analysis/b40/var_$VAR.sh || exit 1
cd ~/sumo-rl/fair-tsc; Q=$QDIR; K=~/sumo-rl/checkpoints; H=$(hostname -s); S=x31
while pgrep -u $USER -f "[t]rain_fair_tsc_cox_merged" > /dev/null; do sleep 60; done
: > $Q/manifest_${S}_$H.txt
while read name s glob; do d=$(ls -d $K/${glob}2* 2>/dev/null | tail -1)
  [ -n "$d" ] && [ -e $d/ep_3000.pt ] && echo "$name $s $d" >> $Q/manifest_${S}_$H.txt || echo "[$(date +%d-%H:%M:%S)] $H INCOMPLETE $name s$s" >> $Q/pipeline.txt
done < $Q/launched_${S}_$H.txt
echo "[$(date +%d-%H:%M:%S)] $H $S training done ($(wc -l < $Q/manifest_${S}_$H.txt) policies), evaluation with vehicle = 1.2" >> $Q/pipeline.txt
touch $Q/DONE_train_${S}_$H
JOBLIST="val:m0 test:m0" bash analysis/b40/eval_b40_w12.sh $Q/manifest_${S}_$H.txt
bash analysis/b40/eval_abc_w12.sh $Q/manifest_${S}_$H.txt
bash analysis/b40/eval_a2_w12.sh $Q/manifest_${S}_$H.txt
touch $Q/DONE_all_${S}_$H
