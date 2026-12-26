#!/bin/bash
# Smoke test of a variant: 4 episodes of MAPPO s24 -> calibration -> ptot and FIT (weight 1) -> evaluation -> table.   usage: bash smoke_var.sh c120|free
v=$1; O=~/sumo-rl/outputs; export VAR=$v QDIR=$O/b40t_$v TAGBASE=b40t$v
cd ~/sumo-rl/fair-tsc; rm -rf $QDIR; mkdir -p $QDIR
EP=$([ $v = c120 ] && echo 120 || echo 108)
export STEPS=$((4 * EP)) SAVE=2 LAST=0004 EPS="0002 0004" JOBLIST="val:m0 test:m0 test:m3 test:m4" JOBS=24 SKIP_CONV=1 GAP=2
head -1 analysis/b40/runs_mappo.txt > $QDIR/runs_mappo.txt; printf "ptot:person:1:24\nfit:person:1:24\n" > $QDIR/runs.txt
RUNS=$QDIR/runs_mappo.txt FROM=1 TO=1 NEED_GO=0 MARK=DONE_mappo STAGE=s1 bash analysis/b40/train_b40.sh
bash analysis/b40/master_b40.sh
RUNS=$QDIR/runs.txt FROM=1 TO=2 bash analysis/b40/train_b40.sh
source ~/sumo-rl/fair-tsc/analysis/b40/env_b40.sh
SEEDS=24 EPS="0002 0004" AGG_OUT=$QDIR/agg python analysis/b40/agg_b40.py > $QDIR/agg.txt 2>&1
touch $QDIR/SMOKE_DONE
