"""Mirror training CSV logs into TensorBoard (no change to the training code).

    python tb_sync.py --outputs ../outputs --logdir ../tb_logs [--loop 120] [--match nyc_real]

For every run directory under --outputs that has train_log.csv (and optionally
convergence_eval.csv), new rows are appended as TensorBoard scalars under
--logdir/<run name>.  Progress per run is kept in --logdir/.tb_sync_state.json,
so the script can be re-run or left looping while runs are still training.

Tags (x axis = episode):
  1_return/*      return_mean, relative cost (return / omega mean), by flow level
  2_fairness/*    T_inter, C_fair_ema, lambda, PID terms, gap_mean / gap_max, Gamma
  3_ppo/*         entropy, approx_kl, clip_frac, explained_var, value_loss, policy_loss
  4_traffic/*     completion (arrived / departed), teleports, violations, forced / ignored requests
  5_conv_eval/*   greedy evaluation on fixed train omegas (per block and mean relative cost)
"""

import argparse
import glob
import json
import math
import os
import time

import pandas as pd
from torch.utils.tensorboard import SummaryWriter

TRAIN_TAGS = {
    "return_mean": "1_return/return_mean",
    "T_inter": "2_fairness/T_inter",
    "C_fair_ema": "2_fairness/C_fair_ema",
    "lambda_fair": "2_fairness/lambda",
    "pid_error": "2_fairness/pid_error",
    "pid_integral": "2_fairness/pid_integral",
    "pid_derivative": "2_fairness/pid_derivative",
    "gap_mean": "2_fairness/gap_mean",
    "gap_max": "2_fairness/gap_max",
    "gamma_mean": "2_fairness/Gamma_mean",
    "fair_cost": "2_fairness/fair_cost",
    "entropy": "3_ppo/entropy",
    "approx_kl": "3_ppo/approx_kl",
    "clip_frac": "3_ppo/clip_frac",
    "explained_var": "3_ppo/explained_var",
    "value_loss": "3_ppo/value_loss",
    "policy_loss": "3_ppo/policy_loss",
    "adv_std_raw": "3_ppo/adv_std_raw",
    "teleported_total": "4_traffic/teleports",
    "risk_events": "4_traffic/violation_events",
    "risk_vehicle_slowdowns": "4_traffic/yield_slowdowns",
    "forced_advances": "4_traffic/forced_advances",
    "ignored_requests": "4_traffic/ignored_requests",
}


def finite(x) -> bool:
    try:
        return math.isfinite(float(x))
    except (TypeError, ValueError):
        return False


def read_csv(path):
    try:
        return pd.read_csv(path)
    except (pd.errors.EmptyDataError, FileNotFoundError):
        return None


def sync_run(run_dir, logdir, state, writers):
    name = os.path.basename(run_dir.rstrip("/"))
    st = state.setdefault(name, {"train": 0, "conv": 0})
    t = read_csv(os.path.join(run_dir, "train_log.csv"))
    c = read_csv(os.path.join(run_dir, "convergence_eval.csv"))
    new_t = t is not None and len(t) > 0 and int(t.episode.max()) > st["train"]
    new_c = c is not None and len(c) > 0 and int(c.episode.max()) > st["conv"]
    if not (new_t or new_c):
        return 0
    w = writers.get(name)
    if w is None:
        w = writers[name] = SummaryWriter(os.path.join(logdir, name), flush_secs=30)
        cfg = os.path.join(run_dir, "run_config.json")
        if os.path.exists(cfg) and st["train"] == 0:
            w.add_text("run_config", "```\n" + open(cfg, encoding="utf-8").read()[:20000] + "\n```", 0)
    n = 0
    if new_t:
        t["flow"] = t.block.astype(str).str.startswith("x1").map({True: "high", False: "low"})
        # relative cost: return / running mean of that omega's returns so far (lower = better)
        t["rel"] = t.return_mean / t.groupby("omega_id").return_mean.transform(lambda s: s.expanding().mean())
        t["compl"] = t.arrived_total / t.departed_total.where(t.departed_total > 0)
        for _, r in t[t.episode > st["train"]].iterrows():
            ep = int(r.episode)
            for col, tag in TRAIN_TAGS.items():
                if col in r and finite(r[col]):
                    w.add_scalar(tag, float(r[col]), ep)
            if finite(r.rel):
                w.add_scalar("1_return/rel_cost_vs_omega_running_mean", float(r.rel), ep)
            w.add_scalar(f"1_return/return_{r.flow}_flow", float(r.return_mean), ep)
            if finite(r.compl):
                w.add_scalar(f"4_traffic/completion_{r.flow}_flow", float(r.compl), ep)
            n += 1
        st["train"] = int(t.episode.max())
    if new_c:
        c["rel"] = c.network_return / c.groupby("block").network_return.transform(lambda s: s.expanding().mean())
        for ep, g in c[c.episode > st["conv"]].groupby("episode"):
            for _, r in g.iterrows():
                w.add_scalar(f"5_conv_eval/return_{r.block}", float(r.network_return), int(ep))
            w.add_scalar("5_conv_eval/rel_cost_mean", float(g.rel.mean()), int(ep))
        st["conv"] = int(c.episode.max())
    w.flush()
    return n


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--outputs", default=os.path.join(os.path.dirname(__file__), "..", "outputs"))
    p.add_argument("--logdir", default=os.path.join(os.path.dirname(__file__), "..", "tb_logs"))
    p.add_argument("--match", default="nyc_real", help="only runs whose directory name contains this")
    p.add_argument("--loop", type=int, default=0, help="seconds between passes; 0 = run once")
    a = p.parse_args()
    os.makedirs(a.logdir, exist_ok=True)
    state_path = os.path.join(a.logdir, ".tb_sync_state.json")
    state = json.load(open(state_path)) if os.path.exists(state_path) else {}
    writers = {}
    while True:
        runs = sorted(d for d in glob.glob(os.path.join(a.outputs, "*"))
                      if a.match in os.path.basename(d) and os.path.exists(os.path.join(d, "train_log.csv")))
        total = 0
        for d in runs:
            try:
                total += sync_run(d, a.logdir, state, writers)
            except Exception as e:  # one broken CSV must not stop the others
                print(f"[tb_sync] {os.path.basename(d)}: {e}", flush=True)
        json.dump(state, open(state_path, "w"), indent=1)
        print(f"[tb_sync] {time.strftime('%H:%M:%S')} runs={len(runs)} new_rows={total}", flush=True)
        if a.loop <= 0:
            break
        time.sleep(a.loop)
    for w in writers.values():
        w.close()


if __name__ == "__main__":
    main()
