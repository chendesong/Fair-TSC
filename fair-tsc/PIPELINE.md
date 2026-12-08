# Fair-TSC pipeline (4x4 NYC real demand)

Follows `code_reference.tex` and the change list. "change list x.y" / "item n" in code comments
refer to the numbering in `实验修改清单_整理前备份.txt` (the list was reorganised on 2026-12-07).
CPU server, conda env `sumo_rl` (libsumo 1.26). All settings are `FAIR_TSC_*`
environment variables (see `config.py`); each run writes `run_config.json`
(all settings, wall time, episodes) next to `train_log.csv`.

Data: `nets/4x4grid/real_split/manifest.csv` (40 train / 10 val / 32 test omegas).
`env.reset(omega=...)` loads the omega's route file and uses its `sumo_seed`.

## 1. IPPO reference pi_NC (item 19 step 2)

```bash
FAIR_TSC_SEED=24 python -u train_ippo_baseline.py
```
Local critic V(o_i, i), own reward only. `convergence_eval.csv`: every
`FAIR_TSC_CONV_EVAL_EVERY_N` episodes the frozen current policy is run on one
fixed train omega per train block (k = `FAIR_TSC_CONV_EVAL_K`), with a
`conv_ep_XXXX.pt` checkpoint each time. Choose the converged checkpoint from
the per-block curves (item 10).

## 2. Record pi_NC on all 82 omegas (item 19 step 3)

```bash
python -u record_nc_reference.py --ckpt <ippo ckpt> --nc-dir <NC_DIR>
```
Writes `<NC_DIR>/omega_XXX.npz` (per-step R_i^NC) and the IPPO baseline
evaluation rows in `<NC_DIR>/eval/` (item 18: IPPO = frozen pi_NC).

## 3a. Optional: MAPPO-relative cost scale (pending, see change list)

Default is the raw T_inter (T_ref = 1).  To test the relative scale, train
pure MAPPO first and compute T_ref:
```bash
FAIR_TSC_SEED=<s> FAIR_TSC_FAIRNESS_TYPE=none FAIR_TSC_NC_DIR=<NC_DIR> python -u train_fair_tsc_cox_merged.py
python -u evaluate_split.py --ckpt <mappo ckpt seed s> --split train --out-dir <mappo_train_eval_s> --nc-dir <NC_DIR>
python -u compute_t_ref.py --rows <mappo_train_eval_*>/episode_rows.csv --out <T_REF_JSON>
```
T_ref = mean T_inter over all MAPPO seeds and the 40 train omegas (greedy).
Then Fair-TSC (and its E3 ablations) use the same `FAIR_TSC_T_REF_FILE=<T_REF_JSON>` with a relative
`FAIR_TSC_C_TARGET` (e.g. 0.8).

## 3. Train (item 19 step 4), 5 training seeds each

| method | settings |
|---|---|
| Fair-TSC | `FAIR_TSC_FAIRNESS_TYPE=sacrifice_theil FAIR_TSC_NC_DIR=<NC_DIR>` (raw T_inter, C_tar default 1.2) |
| pure MAPPO | `FAIR_TSC_FAIRNESS_TYPE=none` (set `FAIR_TSC_NC_DIR` to log T_inter) |
| absolute fairness (E2) | `FAIR_TSC_FAIRNESS_TYPE=abs_queue` (sigma default 0.05) |
| minimax (E2) | `FAIR_TSC_FAIRNESS_TYPE=minimax` (`FAIR_TSC_MINIMAX_C_TARGET`, default 20) |
| no PID (E3) | Fair-TSC + `FAIR_TSC_LAMBDA=fixed` (`FAIR_TSC_FIXED_LAMBDA`, default 1.0) |
| no credit (E3) | Fair-TSC + `FAIR_TSC_CREDIT=none` |

```bash
FAIR_TSC_SEED=24 FAIR_TSC_FAIRNESS_TYPE=sacrifice_theil \
FAIR_TSC_NC_DIR=... python -u train_fair_tsc_cox_merged.py
```

E4: `FAIR_TSC_CYCLE_LENGTH=60|90|120`, `FAIR_TSC_THEIL_EPS=...`,
`FAIR_TSC_VIOL_MODEL=yang2015_hetero`.

## 4. Validation / test (item 19 steps 5-6, item 20)

```bash
python -u evaluate_split.py --ckpt <ckpt> --split val  --out-dir <dir> --nc-dir <NC_DIR>
python -u evaluate_split.py --ckpt <ckpt> --split test --out-dir <dir> --nc-dir <NC_DIR>
```
Outputs `episode_rows.csv`, `intersection_rows.csv`, `steps/omega_XXX.npz`.
`flow_level` = high (x0 = 1) / low (x0 = 4).

## Local smoke tests (no training)

```bash
python test_fairness.py
python test_cyclic_control.py --seconds 360 --policy random
```
