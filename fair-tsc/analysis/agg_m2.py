# Fairness terms on the linear-wait base under violation model 2 with following (12-21, eval_clean.sh):
# crossing on arrival (alone / group size / someone just crossed) + following while waiting, no waiting-time term.
# m2A = Strasbourg fit, m2B = 14.3 % alone; model-1 rows are read from agg_lw_seeds.csv.  Training has no violation effect.
# Baseline row = linear wait alone; MAPPO (queue reward) and Sen welfare are read from agg_8seed_seeds.csv for reference.
# Weight per term chosen on omegas 40-44 under the old model (mean of efficiency / linear wait and violations / linear wait); reported on 45-49.
# Differences are paired by training seed against linear wait.
import numpy as np, pandas as pd, os, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = "/home/ucemdc3/sumo-rl/outputs/"
SEEDS = tuple(range(24, 32)); LV = ("old", "m2A", "m2B"); NEW = ("m2A", "m2B"); SPL = {"val": list(range(40, 45)), "test": list(range(45, 50))}
BASE = "Linear wait"
M = [("+ Squared wait", "lwobjsqperson"), ("+ Sufficiency", "lwsuffperson"), ("+ Equal (Jain)", "lwequalperson"), ("+ Threshold 120 s", "lwthreshperson"),
     ("+ Bounded sacrifice", "lwsacinter"), ("+ Proportional", "lwpropperson")]
NC = {"old": O + "nc_ref_fz2n_mixed/eval_drain10/episode_rows.csv", "m2A": O + "quick540_clean/m2A/pi_NC_s24/drain_ep3000/episode_rows.csv", "m2B": O + "quick540_clean/m2B/pi_NC_s24/drain_ep3000/episode_rows.csv"}
NC = {k: pd.read_csv(v).set_index("omega_id") for k, v in NC.items()}
ref = pd.read_csv(O + "agg_lw_seeds.csv"); ref = ref[ref.model == "old"]
RUNS = [("MAPPO", "mappo", 0), (BASE, "gutilperson_w1", 1), ("Sen welfare", "gsenperson_w1", 1)] + [(l, f"{b}_w{k}", k) for l, b in M for k in (1, 2, 3)]
rows, miss = [], 0
for lv in NEW:
    for label, nm, k in RUNS:
        for _ in (0,):
            for s in SEEDS:
                ps = [O + f"quick540_clean/{lv}/{nm}_s{s}/drain_ep{e}/episode_rows.csv" for e in (2000, 2500, 3000)]
                if not all(os.path.exists(p) for p in ps): miss += 1; print("MISSING", lv, label, k, s); continue
                xs = [pd.read_csv(p).set_index("omega_id") for p in ps]
                for sp, om in SPL.items():
                    nc = NC[lv].loc[om]
                    rows.append(dict(model=lv, method=label, w=k, seed=s, split=sp, eff=np.mean([(x.loc[om].network_return / nc.network_return).mean() for x in xs]),
                                     viol=np.mean([x.loc[om].violations_total.mean() for x in xs]), veh_wait=np.mean([x.loc[om].veh_wait_mean_s.mean() for x in xs]),
                                     ped_wait=np.mean([x.loc[om].ped_wait_mean_s.mean() for x in xs])))
df = pd.concat([ref, pd.DataFrame(rows)], ignore_index=True); df.to_csv(O + "agg_m2_seeds.csv", index=False); print("missing", miss)
t = df.groupby(["model", "method", "w", "split"], sort=False)[["eff", "viol"]].mean().reset_index()
v = t[(t.model == "old") & (t.split == "val")].copy(); b0 = v[v.method == BASE].iloc[0]
v["score"] = (v.eff / b0.eff + v.viol / b0.viol) / 2
P = v.loc[v.groupby("method", sort=False).score.idxmin()].set_index("method").w; print("chosen weight:"); print(P.to_string())
ORDER = [BASE] + [m for m, _ in M] + ["Sen welfare", "MAPPO"]
out = []
for lv in LV:
    for sp in SPL:
        out.append(dict(model=lv, split=sp, method="pi_NC", w=0, eff=1.0, viol=NC[lv].loc[SPL[sp]].violations_total.mean()))
        b = df[(df.model == lv) & (df.method == BASE) & (df.split == sp)].set_index("seed")
        for label in ORDER:
            d = df[(df.model == lv) & (df.method == label) & (df.w == P[label]) & (df.split == sp)].set_index("seed")
            de, dv = d.eff - b.eff, d.viol - b.viol; n = len(d)
            out.append(dict(model=lv, split=sp, method=label, w=int(P[label]), n=n, eff=d.eff.mean(), eff_se=d.eff.std() / n ** .5, viol=d.viol.mean(), viol_se=d.viol.std() / n ** .5,
                            veh_wait=d.veh_wait.mean(), ped_wait=d.ped_wait.mean(), d_eff=de.mean(), d_eff_se=de.std() / n ** .5, eff_better=int((de < 0).sum()),
                            d_viol=dv.mean(), d_viol_se=dv.std() / n ** .5, viol_better=int((dv < 0).sum())))
S = pd.DataFrame(out); S.to_csv(O + "agg_m2_selected.csv", index=False)
pd.set_option("display.width", 250)
for sp in SPL:
    print("==", sp)
    for lv in LV: print(lv); print(S[(S.model == lv) & (S.split == sp)].drop(columns=["model", "split"]).round(3).to_string(index=False))
if len(sys.argv) > 1: print(t.pivot_table(index=["method", "w"], columns=["model", "split"], values=["eff", "viol"], sort=False).round(3).to_string())
ink, sub, grid, blue, grey = "#191919", "#666666", "#e6e6e6", "#257de0", "#8c8c8c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": grid, "axes.labelcolor": sub, "xtick.color": sub, "ytick.color": sub})
fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=150)
for a, (lv, ttl) in zip(ax, [("old", "Model 1 (violation rises with waiting)"), ("m2A", "Model 2: on arrival + group size + following, Strasbourg fit"), ("m2B", "Model 2: same, 14.3% alone level")]):
    d = S[(S.model == lv) & (S.split == "test") & (S.method != "pi_NC")]; b = d[d.method == BASE].iloc[0]
    a.axvline(b.eff, color=grid, lw=1.2, zorder=1); a.axhline(b.viol, color=grid, lw=1.2, zorder=1)
    for _, r in d.iterrows():
        c = ink if r.method == BASE else grey if r.method in ("MAPPO", "Sen welfare") else blue
        a.errorbar(r.eff, r.viol, xerr=r.eff_se, yerr=r.viol_se, fmt="D" if r.method == BASE else "s" if c == grey else "o", ms=8, color=c, mec="white", mew=1.5, ecolor=c, elinewidth=0.7, zorder=3)
        a.annotate(r.method, (r.eff, r.viol), textcoords="offset points", xytext=(8, 6), fontsize=8.5, color=ink)
    a.set_title(ttl, loc="left", fontsize=10.5, color=ink); a.set_xlabel("Efficiency R / R_NC (lower is better)"); a.set_ylabel("Pedestrian violations per episode (lower is better)")
    a.grid(color=grid, lw=0.5, alpha=0.6); a.set_axisbelow(True); a.margins(x=0.12, y=0.1)
    for s_ in ("top", "right"): a.spines[s_].set_visible(False)
fig.text(0.01, 0.005, "Black diamond: linear-wait baseline; blue: baseline + fairness term; grey squares: references. Mean of 8 training seeds, bars ±1 s.e. Held-out episodes 45–49. "
         "Weight chosen on episodes 40–44 under the old model. Lower-left is better; grey lines mark the baseline.", fontsize=7.5, color=sub)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("/tmp/fairness_m2.png")
