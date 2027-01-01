#!/bin/bash
# Smoke test of a second-city variant (hz / jn): 4 episodes of square waiting, pure efficiency, square + log 200 % -> evaluation -> table.
for v in "$@"; do
  O=~/sumo-rl/outputs; export VAR=$v QDIR=$O/b40t_$v TAGBASE=b40t$v
  cd ~/sumo-rl/fair-tsc; rm -rf $QDIR; mkdir -p $QDIR; cp $O/b40_free/coefs.env $QDIR/; touch $QDIR/GO
  export STEPS=432 SAVE=2 LAST=0004 EPS="0002 0004" JOBLIST="val:m0 test:m0 test:m8" JOBS=8 GAP=2
  printf "mappo:person:0:24\nqueue:person:0:24\nptotp:person:200:24\n" > $QDIR/runs.txt
  RUNS=$QDIR/runs.txt FROM=1 TO=3 STAGE=s1 bash analysis/b40/train_b40.sh
  source ~/sumo-rl/fair-tsc/analysis/b40/env_b40.sh
  SEEDS=24 EPS="0002 0004" AGG_OUT=$QDIR/agg python analysis/b40/agg_b40.py > $QDIR/agg.txt 2>&1
  touch $QDIR/SMOKE_DONE
done
