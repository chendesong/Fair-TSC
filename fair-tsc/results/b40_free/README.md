# Manhattan 4x4 (no cycle), evaluation results of `~/sumo-rl/outputs/b40_free` (snapshot 1 Jan 2027)

Archives keep the server paths (`test/<level>/<run>_s<seed>/drain_ep<ckpt>/`): `episode_rows.csv`, `intersection_rows.csv`, `eval_config.json`.
The raw simulation files (tripinfo, steps, routes_cut) are not included; they can be produced again from the checkpoints with the
evaluation scripts in `fair-tsc/analysis/b40/`.

- `test_<level>.tar.gz`: test scenarios 50-81. m0 = no violations; mA2 / mB / mC / mA = pedestrian models A / B / C / D with vehicle
  red-light running; nA / nB / nC / nD = the same without vehicle red-light running (paper tables); m5-m8, mBp = earlier settings.
- `val.tar.gz`: validation scenarios 40-49, no violations.
- `top_tables_logs.tar.gz`: tables (`table_*.txt`), table scripts (`t_*.py`), training logs, manifests, calibration, evaluation logs.
- `SHA256SUMS`: checksums of the archives.
