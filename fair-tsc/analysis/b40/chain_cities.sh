#!/bin/bash
# 12-27: second and third city on this host, after its low-flow-pedestrians-halved runs (b40_freep) are evaluated.
#   Hangzhou (VAR=hz) then Jinan (VAR=jn): the same 144 runs as b40_freep (runs_all.txt), training then evaluation.
# usage: FROM=a TO=b bash chain_cities.sh
H=$(hostname -s); O=~/sumo-rl/outputs; cd ~/sumo-rl/fair-tsc
VAR=hz STAGE=s1 RUNS=$O/b40_hz/runs_all.txt WAITFOR="$O/b40_freep/DONE_eval_manifest_s1_$H" bash analysis/b40/train_b40.sh
VAR=jn STAGE=s1 RUNS=$O/b40_jn/runs_all.txt bash analysis/b40/train_b40.sh
