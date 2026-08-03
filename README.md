# Fair-TSC

Fair-TSC is a research framework for fairness-aware multi-agent reinforcement learning in traffic signal control. It implements the method described in the latest working manuscript, *Fair-TSC: Dual-Level Fairness-Aware Multi-Agent Reinforcement Learning for Traffic Signal Control*.

> Publication status: manuscript in preparation and not yet submitted. This repository is private and intended for author/collaborator access only.

## Method

Fair-TSC uses centralized training with decentralized execution (CTDE) on top of MAPPO. The framework contains:

- intra-intersection fairness based on a Theil index over phase-service intervals;
- inter-intersection fairness based on the sacrifice gap between the cooperative critic and a frozen IPPO reference critic;
- a normalized dual-level fairness cost with PID-adaptive weighting;
- marginal-contribution credit assignment for agent-specific fairness penalties;
- a Cox-Weibull pedestrian non-compliance disturbance model for mixed vehicle-pedestrian traffic.

The actor is decentralized at execution time. The centralized critic, IPPO reference, and fairness calculations are used during training.

## Repository layout

- `fair-tsc/`: Fair-TSC training, fairness, PPO, network, evaluation, and risk-aware simulation modules.
- `fair-tsc/baselines/ippo.py`: the IPPO reference-policy framework required by the sacrifice-gap objective.
- `sumo_rl/`: the minimal SUMO-RL environment layer used by Fair-TSC.
- `nets/`: the 4x4 SUMO scenarios required by the included framework.

This repository intentionally excludes trained checkpoints, training logs, generated figures, evaluation tables, and machine-specific run metadata.

## Requirements

- Python 3.9+
- SUMO 1.26.0 (the version used by the manuscript)
- PyTorch
- Gymnasium, PettingZoo, NumPy, pandas, sumolib, and TraCI

Install SUMO first and expose its tools:

```bash
export SUMO_HOME=/path/to/sumo
export PYTHONPATH="$SUMO_HOME/tools:$PYTHONPATH"
```

Then install the Python package:

```bash
pip install -e .
```

## Training outline

Set the repository root explicitly:

```bash
export FAIR_TSC_BASE_DIR="$(pwd)"
```

First train the IPPO reference critic:

```bash
python fair-tsc/train_ippo_baseline.py
```

Then train Fair-TSC with the frozen reference checkpoint:

```bash
export FAIR_TSC_T_WARM=0
export FAIR_TSC_UE_CKPT=/path/to/ippo/final.pt
python fair-tsc/train_fair_tsc_cox_merged.py
```

The default configuration follows the current manuscript's 4x4 mixed vehicle-pedestrian setting. Parameters can be overridden through the `FAIR_TSC_*` environment variables defined in `fair-tsc/config.py`.

## Artifact policy

Do not commit generated artifacts. The ignore rules cover `outputs/`, `checkpoints/`, model weights, logs, arrays, and experiment result files. Share large or sensitive artifacts through an approved private storage channel instead.

## Attribution

The environment layer is derived from [SUMO-RL](https://github.com/LucasAlegre/sumo-rl) and remains under the included MIT License. Fair-TSC research code is maintained by the manuscript authors. A formal paper citation will be added after submission.
