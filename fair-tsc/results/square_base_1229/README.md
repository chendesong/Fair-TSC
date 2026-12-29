# Results with the square-waiting base (archived 29 Dec 2026)

Snapshot of the 12-25 rerun before every fairness term moves to the linear base (person queue).
Until this date sufficiency, Jain, max-min and "square + log" were added to the square-waiting reward
(-COEF_UTIL x sum of the current waiting times), Sen and square waiting replaced the base, and only
pure efficiency and "linear + log" used the linear base. From 29 Dec the table keeps one base (linear).

Setting: MAPPO, 5 s decisions, 540 s control + 900 s warm-up, no cycle (NS / EW / PED), seeds 24-31,
checkpoints 2000 / 2500 / 3000; test violation setting m8 (Yang et al. 2015 without crossing on arrival
+ vehicle red-light running by drivers who obey yellow, share 0.32).

- `table_manhattan_m5_m8.txt`, `table_manhattan_m0_m8_with_violation_reward.txt` (`t8.py`, `t8_vr.py`) - Manhattan 4x4, 8 methods (+ violations in the reward).
- `table_hangzhou_full_flow.txt` (`t8_hzf.py`) - Hangzhou 4x4 at the original flow, with the per-intersection queue comparison.
- `agg_b40_free*`, `agg_b40_freep*`, `agg_b40_hzf*` - summary and per-seed tables (Manhattan, Manhattan with pedestrians halved, Hangzhou full flow); `sweep.py`, `agg_b40_free_sweep.txt` - weight sweeps of linear + log and square + log.
- `coefs.env`, `coefs_hzf.env` - calibrated weights of the fairness terms.
- `<run folder>_<split>_<setting>.tar.gz` - per run (policy, seed, checkpoint): `episode_rows.csv`, `intersection_rows.csv`, `eval_config.json`.
  All methods are included, not only the square-based ones.

Not included: per-step logs, trip files, cut route files, checkpoints. Jinan at the original flow was still training.
