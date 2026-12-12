"""Mirror training CSV logs into a small, readable TensorBoard view (training code untouched).

    python tb_sync.py --outputs ../outputs --logdir ../tb_logs [--loop 120]

Each run gets a short name (method_episodes[_tag]) and only the curves needed
to judge convergence, already smoothed (moving average over --window episodes),
so TensorBoard's own smoothing should be set to 0:

  1_cost_vs_piNC   network cost relative to pi_NC on the same omega
                   (training return / greedy pi_NC return; 1 = as good as pi_NC, lower = better)
  2_T_inter        inter-intersection Theil of sacrifice gaps (MAPPO / Fair-TSC)
  3_lambda         fairness multiplier (Fair-TSC only, raw)
  4_entropy        policy entropy (flat = policy has settled)
  5_ippo_greedy    IPPO only: greedy eval on 8 fixed train omegas, mean cost relative to pi_NC
"""

import argparse
import glob
import json
import os
import re
import time

import pandas as pd
from torch.utils.tensorboard import SummaryWriter

N_AGENTS = 16


def run_settings(run_dir):
    """Upper-case config of a run (run_config.json), or {}."""
    try:
        cfg = json.load(open(os.path.join(run_dir, "run_config.json"), encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return cfg.get("config", cfg)


def run_dt(s):
    return int(s.get("DELTA_TIME", 10))               # runs before 12-12 had no 5 s option


def budget_episodes_of(s):
    steps_per_ep = int(s.get("NUM_SECONDS", 3600)) // run_dt(s)
    return int(s.get("TOTAL_STEPS", 0)) // steps_per_ep


def read_csv(path):
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return None


def short_name(run_dir):
    """mappo_4x4_nyc_real_s24_ep3000_riga_20261209_0914 -> MAPPO_3000_s24_riga."""
    base = os.path.basename(run_dir.rstrip("/"))
    s = run_settings(run_dir)
    method = base.split("_4x4")[0]
    label = {"ippo": "IPPO", "mappo": "MAPPO", "fair_tsc": "Fair"}.get(method, method)
    eps = budget_episodes_of(s)
    parts = [label, str(eps) if eps else "?"]
    if run_dt(s) != 10:
        parts.append(f"dt{run_dt(s)}")              # 5 s decision interval (12-12 on)
    if method == "fair_tsc":
        ct = s.get("FAIR_C_TARGET")
        if ct is not None:
            parts.append(f"Ctar{float(ct):g}")
        kp, lmax = s.get("PID_KP"), s.get("PID_LAMBDA_MAX")
        if kp is not None and float(kp) != 5.0:          # main setting K_P 5, lambda_max 10
            parts.append(f"KP{float(kp):g}")
        if lmax is not None and float(lmax) != 10.0:
            parts.append(f"Lmax{float(lmax):g}")
    seed = s.get("SEED")
    if seed is None:
        m = re.search(r"_s(\d+)_", base)
        seed = m.group(1) if m else "?"
    parts.append(f"s{seed}")                         # one curve per training seed
    m = re.search(r"_ep\d+_([a-z]+)_\d{8}", base)
    if m:
        parts.append(m.group(1))                     # host tag (two MAPPO s24 runs on riga / budapest)
    return "_".join(parts), base


def load_nc_reference(nc_eval):
    """Greedy pi_NC network return per omega (from record_nc_reference.py eval rows)."""
    d = read_csv(nc_eval)
    if d is None:
        return {}
    return d.groupby("omega_id").network_return.mean().to_dict()


def sync_run(run_dir, logdir, state, writers, nc_refs, window):
    name, base = short_name(run_dir)
    nc_ref = nc_refs.get(run_dt(run_settings(run_dir)), {})   # pi_NC recorded at the same Delta t
    st = state.setdefault("_runs", {}).setdefault(base, {"train": 0, "conv": 0})
    t = read_csv(os.path.join(run_dir, "train_log.csv"))
    c = read_csv(os.path.join(run_dir, "convergence_eval.csv"))
    new_t = t is not None and len(t) > 0 and int(t.episode.max()) > st["train"]
    new_c = c is not None and len(c) > 0 and int(c.episode.max()) > st["conv"]
    if not (new_t or new_c):
        return 0
    w = writers.get(base)
    if w is None:
        names = state.setdefault("_names", {})
        if base not in names:                          # keep short names unique and stable
            taken = set(names.values())
            names[base] = name if name not in taken else f"{name}_{base[-13:]}"
        name = names[base]
        w = writers[base] = SummaryWriter(os.path.join(logdir, name), flush_secs=30)
    n = 0
    ma = lambda s: s.rolling(window, min_periods=max(5, window // 5)).mean()
    if new_t:
        curves = {"4_entropy": ma(t.entropy)}
        if nc_ref:
            cost = (N_AGENTS * t.return_mean) / t.omega_id.map(nc_ref)   # both negative -> positive ratio
            curves["1_cost_vs_piNC"] = ma(cost)
        if "T_inter" in t and t.T_inter.notna().any():
            curves["2_T_inter"] = ma(t.T_inter)
        if name.startswith("Fair") and "lambda_fair" in t:
            curves["3_lambda"] = t.lambda_fair
        keep = t.episode > st["train"]
        for tag, s in curves.items():
            for ep, v in zip(t.episode[keep], s[keep]):
                if pd.notna(v):
                    w.add_scalar(tag, float(v), int(ep))
        n = int(keep.sum())
        st["train"] = int(t.episode.max())
    if new_c and nc_ref:
        c["cost"] = c.network_return / c.omega_id.map(nc_ref)
        for ep, g in c[c.episode > st["conv"]].groupby("episode"):
            if g.cost.notna().any():
                w.add_scalar("5_ippo_greedy", float(g.cost.mean()), int(ep))
        st["conv"] = int(c.episode.max())
    w.flush()
    return n


def budget_episodes(run_dir):
    return budget_episodes_of(run_settings(run_dir))


def main():
    here = os.path.dirname(os.path.abspath(__file__))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", default=os.path.join(here, "..", "outputs"))
    p.add_argument("--logdir", default=os.path.join(here, "..", "tb_logs"))
    p.add_argument("--nc-eval", default=os.path.join(here, "..", "outputs", "nc_ref_ippo_s24_ep650", "eval",
                                                     "episode_rows.csv"),
                   help="pi_NC eval rows for Delta t = 10 s runs")
    p.add_argument("--nc-eval-dt5", default=os.path.join(here, "..", "outputs", "nc_ref_dt5", "eval",
                                                         "episode_rows.csv"),
                   help="pi_NC eval rows for Delta t = 5 s runs (cost curve skipped until it exists)")
    p.add_argument("--match", default="nyc_real", help="only runs whose directory name contains this")
    p.add_argument("--min-episodes", type=int, default=3000,
                   help="only runs whose budget in episodes is at least this; 0 = all")
    p.add_argument("--window", type=int, default=50, help="moving-average window (episodes)")
    p.add_argument("--loop", type=int, default=0, help="seconds between passes; 0 = run once")
    a = p.parse_args()
    os.makedirs(a.logdir, exist_ok=True)
    state_path = os.path.join(a.logdir, ".tb_sync_state.json")
    state = json.load(open(state_path)) if os.path.exists(state_path) else {}
    nc_refs = {10: load_nc_reference(a.nc_eval), 5: load_nc_reference(a.nc_eval_dt5)}
    writers = {}
    while True:
        runs = sorted(d for d in glob.glob(os.path.join(a.outputs, "*"))
                      if a.match in os.path.basename(d) and os.path.exists(os.path.join(d, "train_log.csv"))
                      and budget_episodes(d) >= a.min_episodes)
        total = 0
        for d in runs:
            try:
                total += sync_run(d, a.logdir, state, writers, nc_refs, a.window)
            except Exception as e:  # one broken CSV must not stop the others
                print(f"[tb_sync] {os.path.basename(d)}: {e!r}", flush=True)
        json.dump(state, open(state_path, "w"), indent=1)
        print(f"[tb_sync] {time.strftime('%H:%M:%S')} runs={len(runs)} new_rows={total}", flush=True)
        if a.loop <= 0:
            break
        time.sleep(a.loop)
    for w in writers.values():
        w.close()


if __name__ == "__main__":
    main()
