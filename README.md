# Fair-TSC experiment data (branch `data`)

Archives copied from the experiment servers on 2026-12-20. Code is on the code branches of this repository.
Excluded everywhere: per-step traces (`steps/*.npz`), SUMO `tripinfo` / route XML files, and checkpoints other than those listed below.

## results_fairness_comparison/  (8 fairness terms + MAPPO, seeds 24-31)
| file | content |
|---|---|
| `results_fairness_comparison_main.tar.gz` | training logs and old-violation-model evaluations: `quick540_g2o`, `quick540_g2`, `quick540_g3` (seeds 24-27), `quick540_g5` (training logs, seeds 28-31), pi_NC references `nc_ref_fz2n*`, aggregate tables `agg_*.csv` and the scripts that made them |
| `results_fairness_comparison_violmodel_old.tar.gz` | seeds 28-31 evaluated under the old (`mixed`) violation model |
| `results_fairness_comparison_violmodel_tfA.tar.gz` | seeds 24-31 under the two-feature violation model, Strasbourg level |
| `results_fairness_comparison_violmodel_tfB.tar.gz` | seeds 24-31 under the two-feature model, 14.3 % immediate crossing when alone |
| `results_fairness_comparison_tf_logs.tar.gz` | evaluation logs and the checkpoint manifests |

Final tables: `agg_8seed_selected.csv` (per method), `agg_8seed_seeds.csv` (per seed), inside the main archive.

## checkpoints_fairness_comparison/
One archive per training seed (24-31): for every method and weight, `ep_2000.pt`, `ep_2500.pt`, `ep_3000.pt`, `final.pt` (the three checkpoints the evaluation averages over). Seed 24 also holds the pi_NC (IPPO) checkpoint.

## results_earlier/
| file | content |
|---|---|
| `results_earlier_quick540.tar.gz` | earlier quick-test series (`quick540_*`) |
| `results_earlier_other.tar.gz.part00` ... `part09` | all other output folders. Join first: `cat results_earlier_other.tar.gz.part* | tar xz` |

## Not included
- Third-party pedestrian datasets (Strasbourg: Zenodo 10.5281/zenodo.13911780; the Brazil data set): get them from their publishers.
- The remaining training checkpoints (about 40 GB) stay on the servers.

## Waiting-time retraining (2026-12-24, code commit 35bf205)
Reward base = sum of current waiting times, a vehicle counted as 1.5 persons; training without pedestrian violations. pi_NC retrained with the same reward.

| file | content |
|---|---|
| `checkpoints_waiting_time_w15/checkpoints_w15_seed24.tar.gz` ... `seed31` | per seed, 23 policies: MAPPO, Sen, and sufficiency / equality / 120 s threshold / proportional fairness / bounded sacrifice at 3 weights, plus sufficiency with pedestrian line 30 s and 50 s at 3 weights; `ep_2000.pt`, `ep_2500.pt`, `ep_3000.pt` |
| `checkpoints_waiting_time_w15/checkpoints_w15_piNC.tar.gz` | pi_NC (IPPO, seed 24): `ep_1000`, `ep_2000`, `ep_2500`, `ep_3000`, `final` |
| `results_waiting_time_w15/results_w15_training.tar.gz` | `quick540_w15` (training logs, `convergence.txt`, `coefs.env`, calibration runs) and `nc_ref_w15` (pi_NC reference) |

`results_waiting_time_w15/results_w15_eval.tar.gz`: evaluation on episodes 40-49 without pedestrian violations (m0) and under violation models 1-4 (m1-m4): `episode_rows.csv` per policy and checkpoint, tables `agg_w15.csv`, `agg_w15_seeds.csv`.
