# Fairness comparison (12-19/20): 8 fairness terms + MAPPO, seeds 24-27, drain eval, late ep 2000/2500/3000.
# Weight chosen per method on omegas 40-44 by the mean of (efficiency / MAPPO) and (violations / MAPPO); reported on 45-49.
import numpy as np, pandas as pd, os, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = "/home/ucemdc3/sumo-rl/outputs/"
nc_all = pd.read_csv(O + "nc_ref_fz2n_mixed/eval_drain10/episode_rows.csv").set_index("omega_id")
SPL = {"val": list(range(40, 45)), "test": list(range(45, 50))}
COLS = ["violations_total", "veh_wait_mean_s", "ped_wait_mean_s"]
M = [("MAPPO", "g2o", "mappo_w0", (0,)), ("Linear wait", "g3", "gutilperson", (1,)), ("Squared wait", "g2o", "gobjsqperson", (1, 2, 3)),
     ("Sufficiency", "g3", "gsuffperson", (1, 2, 3)), ("Equal (Jain)", "g3", "gequalperson", (1, 2, 3)), ("Threshold 120 s", "g3", "gthreshperson", (1, 2, 3)),
     ("Bounded sacrifice", "g3", "gsacinter", (1, 2, 3)), ("Proportional", "g3", "gpropperson", (1, 2, 3)), ("Sen welfare", "g3", "gsenperson", (1,))]
rows = []
for label, tag, name, ws in M:
    for k in ws:
        for s in (24, 25, 26, 27):
            nm = name if k == 0 else f"{name}_w{k}"
            ds = [O + f"quick540_{tag}/val_mixed_{nm}_s{s}/drain_ep{e}" for e in (2000, 2500, 3000)]
            if not all(os.path.exists(d + "/episode_rows.csv") for d in ds): print("MISSING", label, k, s); continue
            for sp, om in SPL.items():
                l = []
                for d in ds:
                    e = pd.read_csv(d + "/episode_rows.csv").set_index("omega_id").loc[om]; nc = nc_all.loc[om]
                    r = dict(eff=(e.network_return / nc.network_return).mean()); r.update({c: e[c].mean() for c in COLS}); l.append(r)
                rows.append(dict(method=label, w=k, seed=s, split=sp, **pd.DataFrame(l).mean().to_dict()))
df = pd.DataFrame(rows); df.to_csv(O + "agg_cmp_seeds.csv", index=False)
g = df.groupby(["method", "w", "split"], sort=False)
t = g[["eff"] + COLS].mean(); t["eff_se"] = g.eff.std() / 2; t["viol_se"] = g.violations_total.std() / 2; t["n"] = g.size(); t = t.reset_index()
mp = t[t.method == "MAPPO"].set_index("split")
v = t[t.split == "val"].copy(); v["score"] = (v.eff / mp.loc["val", "eff"] + v.violations_total / mp.loc["val", "violations_total"]) / 2
pick = v.loc[v.groupby("method", sort=False).score.idxmin()].set_index("method").w
pd.set_option("display.width", 250)
import sys
if len(sys.argv) > 1:
    print("all weights:"); print(t.pivot_table(index=["method", "w"], columns="split", values=["eff", "violations_total"], sort=False).round(3).to_string())
out = []
for label, *_ in M:
    for sp in SPL:
        r = t[(t.method == label) & (t.w == pick[label]) & (t.split == sp)].iloc[0]
        d = df[(df.method == label) & (df.w == pick[label]) & (df.split == sp)].set_index("seed"); m0 = df[(df.method == "MAPPO") & (df.split == sp)].set_index("seed")
        de, dv = d.eff - m0.eff, d.violations_total - m0.violations_total
        out.append(dict(method=label, w=int(pick[label]), split=sp, eff=r.eff, eff_se=r.eff_se, viol=r.violations_total, viol_se=r.viol_se, veh_wait=r.veh_wait_mean_s, ped_wait=r.ped_wait_mean_s,
                        d_eff=de.mean(), d_viol=dv.mean(), d_viol_se=dv.std() / 2, eff_better=int((de < 0).sum()), viol_better=int((dv < 0).sum())))
S = pd.DataFrame(out); S.to_csv(O + "agg_cmp_selected.csv", index=False)
print("drawn")
ink, sub, grid, blue = "#191919", "#666666", "#e6e6e6", "#257de0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": grid, "axes.labelcolor": sub, "xtick.color": sub, "ytick.color": sub})
fig, ax = plt.subplots(1, 2, figsize=(12.5, 5.2), dpi=160)
for a, (sp, ttl) in zip(ax, [("val", "Episodes 40–44 (used to choose the weight) — lower-left is better"), ("test", "Episodes 45–49 (held out) — lower-left is better")]):
    d = S[S.split == sp]; m0 = d[d.method == "MAPPO"].iloc[0]
    a.axvline(m0.eff, color=grid, lw=1.2, zorder=1); a.axhline(m0.viol, color=grid, lw=1.2, zorder=1)
    for _, r in d.iterrows():
        c = ink if r.method == "MAPPO" else blue
        a.errorbar(r.eff, r.viol, xerr=r.eff_se, yerr=r.viol_se, fmt="D" if r.method == "MAPPO" else "o", ms=8, color=c, mec="white", mew=1.5, ecolor=c, elinewidth=0.7, alpha=0.95, zorder=3)
        off, ha = {("test", "Squared wait"): ((-8, -15), "right"), ("test", "Proportional"): ((8, 10), "left"), ("val", "Sen welfare"): ((-8, 8), "right")}.get((sp, r.method), ((8, 6), "left"))
        a.annotate(r.method if r.method in ("MAPPO", "Linear wait", "Sen welfare") else f"{r.method} (w{r.w})", (r.eff, r.viol), textcoords="offset points", xytext=off, ha=ha, fontsize=8.5, color=ink)
    a.set_title(ttl, loc="left", fontsize=10.5, color=ink); a.set_xlabel("Efficiency R / R_NC (lower is better)"); a.set_ylabel("Pedestrian violations per episode (lower is better)")
    a.grid(color=grid, lw=0.5, alpha=0.6); a.set_axisbelow(True)
    for s_ in ("top", "right"): a.spines[s_].set_visible(False)
fig.text(0.01, 0.005, "Points: mean of 4 training seeds; bars: ±1 s.e. Grey lines mark MAPPO. Each fairness term is shown at the weight chosen on episodes 40–44.", fontsize=7.5, color=sub)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("/tmp/fairness_comparison.png")
