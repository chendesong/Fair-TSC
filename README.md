# Pedestrian-Aware SUMO-RL Research Fork

A research fork of [LucasAlegre/sumo-rl](https://github.com/LucasAlegre/sumo-rl) for studying **pedestrian-aware reinforcement learning for traffic-signal control**.

The upstream project provides Gymnasium and PettingZoo environments for SUMO. This fork adds experimental pedestrian behavior, safety, and congestion components for joint vehicle–pedestrian signal control.

## Research extensions in this fork

- An exclusive pedestrian phase in the traffic-signal action space
- Pedestrian waiting-time and queue-aware reward components
- Configurable pedestrian reward weights
- A Cox–Weibull non-compliance model in which violation risk grows with waiting time and is moderated by traffic flow
- Store-and-forward spillback estimates based on lane length and jam density
- CO₂, queue, speed, pressure, and waiting-time reward options
- Multi-objective rewards with optional scalarization
- Gymnasium and PettingZoo compatibility inherited from SUMO-RL

> **Status:** experimental research code. Validate the network phase definitions, pedestrian crossings, reward weights, and behavior-model parameters before drawing conclusions or using the system operationally.

## Installation

### 1. Install SUMO

Follow the official [SUMO installation guide](https://sumo.dlr.de/docs/Installing/index.html), then set:

```bash
export SUMO_HOME=/path/to/sumo
export PYTHONPATH="$SUMO_HOME/tools:$PYTHONPATH"
```

### 2. Install this repository

```bash
git clone https://github.com/chendesong/sumo-rl.git
cd sumo-rl
pip install -e .
```

The package requires Python 3.9 or newer and includes Gymnasium, PettingZoo, NumPy, pandas, Pillow, sumolib, and TraCI dependencies.

## Basic environment usage

```python
import gymnasium as gym
import sumo_rl

env = gym.make(
    "sumo-rl-v0",
    net_file="path/to/network.net.xml",
    route_file="path/to/routes.rou.xml",
    out_csv_name="outputs/run",
    use_gui=False,
    num_seconds=3600,
)

observation, info = env.reset()

terminated = truncated = False
while not (terminated or truncated):
    action = env.action_space.sample()
    observation, reward, terminated, truncated, info = env.step(action)

env.close()
```

For multi-agent experiments, use the PettingZoo AEC or parallel environment exposed by `sumo_rl.env` and `sumo_rl.parallel_env`.

## Pedestrian-aware signal model

The modified `TrafficSignal` class assumes a signal program with controllable green phases and automatically generated yellow transitions. In the three-phase research setup:

- action `0` serves north–south vehicle movements;
- action `1` serves east–west vehicle movements;
- action `2` serves an exclusive pedestrian phase.

Crossing IDs are currently expected to follow the SUMO internal-edge pattern `:<signal-id>_c0` through `:<signal-id>_c3`. Adapt this mapping when using another network.

### Behavior and congestion parameters

The code exposes experimental defaults for:

- Weibull waiting-time scale `lambda_w`;
- Weibull shape `k_w`;
- flow deterrence coefficient `beta_f`;
- jam-density factor `kappa_jam`;
- pedestrian queue and waiting-time reward weights.

Treat these values as calibration parameters, not universal constants.

## Recommended evaluation

Compare the learned controller with fixed-time and max-pressure baselines using:

- mean and maximum pedestrian waiting time;
- pedestrian violation rate;
- vehicle delay and queue length;
- throughput;
- spillback frequency;
- CO₂ emissions;
- reward stability across multiple random seeds.

Keep training and evaluation traffic demand separate and report the exact SUMO version, scenario files, seeds, and reward weights.

## Upstream project

The reusable environment, packaging, documentation structure, and much of the core API come from [SUMO-RL](https://github.com/LucasAlegre/sumo-rl). Refer to the upstream [documentation](https://lucasalegre.github.io/sumo-rl/) for the general environment API.

This fork is intended to document and evaluate the additional pedestrian-aware research components. Issues that reproduce on unmodified SUMO-RL should be reported upstream.

## License and attribution

SUMO-RL is distributed under the MIT License. Preserve the upstream copyright and license notices when redistributing this fork.
