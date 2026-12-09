#!/bin/bash
# Start (or restart) the CSV->TensorBoard sync loop and the TensorBoard server on this host.
# View from the laptop:  ssh -N monaco-tb   then open http://localhost:6006
if [ -f /opt/anaconda3/etc/profile.d/conda.sh ]; then source /opt/anaconda3/etc/profile.d/conda.sh; else source ~/miniforge3/etc/profile.d/conda.sh; fi
conda activate ~/sumo_rl
cd ~/sumo-rl/fair-tsc
PORT=${TB_PORT:-16006}
mkdir -p ~/sumo-rl/tb_logs
pkill -u "$USER" -f "tb_sync.py --outputs" 2>/dev/null
pkill -u "$USER" -f "tensorboard --logdir $HOME/sumo-rl/tb_logs" 2>/dev/null
sleep 1
setsid nohup python -u tb_sync.py --outputs ~/sumo-rl/outputs --logdir ~/sumo-rl/tb_logs --loop 120 \
    > ~/sumo-rl/tb_logs/sync.log 2>&1 < /dev/null &
setsid nohup tensorboard --logdir $HOME/sumo-rl/tb_logs --host 127.0.0.1 --port $PORT --reload_interval 60 \
    > ~/sumo-rl/tb_logs/tensorboard.log 2>&1 < /dev/null &
echo "tb_sync + tensorboard started on $(hostname -s):$PORT"
