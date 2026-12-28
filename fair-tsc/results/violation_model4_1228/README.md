# Results under the original violation model 4 (archived 28 Dec 2026)

Test-set results of the 12-25 rerun under pedestrian violation model 4 (`yang2015_joint`: crossing on arrival + waiting hazard,
Yang et al. 2015), the setting used until 28 Dec 2026. From then on the test setting is "m8" (model 4 without crossing on arrival
+ vehicle red-light running); the evaluation details of model 4 were removed from the server after this upload.

- `agg_b40_free*.csv / .txt` — Manhattan, no cycle: summary tables (mean per method, weight, flow level) and per-seed tables.
- `agg_b40_freep*` — Manhattan, low flow with pedestrians halved.
- `p06_summary/` — Hangzhou and Jinan with pedestrians = 0.6 x vehicles (run deleted, summary only).
- `b40_free_test_m4.tar.gz`, `b40_freep_test_m4.tar.gz`, `b40_hz_test_m4.tar.gz` — per run (policy, seed, checkpoint):
  `episode_rows.csv`, `intersection_rows.csv`, `eval_config.json`.  The Hangzhou file (pedestrians = 1.3 x vehicles) is partial:
  108 of 144 policies were evaluated under model 4 before the setting changed.
- `table_m0_m4_m5_m6_m7.txt`, `table_m5_m8.txt` (+ `alt_tab.py`, `t8.py`) — Manhattan, 8 methods, test set, under
  m0 no violations, m4, m5 (m4 without crossing on arrival), m6 (m4 + vehicle red-light running, drivers ignore yellow),
  m7 (m5 + the same), m8 (m5 + vehicle red-light running, drivers obey yellow, share 0.32).

Not included (too large, removed with the details): per-step logs (`steps`), trip files (`tripinfo`), cut route files.
