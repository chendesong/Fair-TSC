# Violation model 3 (12-22, eval_m3.sh): Zhu, Sze & Bai 2021 (Hong Kong), Table 3 Model 1; validation episodes 40-44.
# m3 = the model alone; m3g = the same decision + the 6.3 s gap rule of models 1 and 2.
# Model 1 and model 2 (Strasbourg fit) rows of the same episodes are read from agg_m2_seeds.csv.
# Weight per term = the one chosen before (episodes 40-44 under model 1, agg_m2_selected.csv).  Differences are paired by training seed against linear wait.
import numpy as np, pandas as pd, os, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = "/home/ucemdc3/sumo-rl/outputs/"
SEEDS = tuple(range(24, 32)); NEW = ("m3", "m3g"); OM = list(range(40, 45)); BASE = "Linear wait"
M = [("+ Squared wait", "lwobjsqperson"), ("+ Sufficiency", "lwsuffperson"), ("+ Equal (Jain)", "lwequalperson"), ("+ Threshold 120 s", "lwthreshperson"),
     ("+ Bounded sacrifice", "lwsacinter"), ("+ Proportional", "lwpropperson")]
RUNS = [("MAPPO", "mappo", 0), (BASE, "gutilperson_w1", 1), ("Sen welfare", "gsenperson_w1", 1)] + [(l, f"{b}_w{k}", k) for l, b in M for k in (1, 2, 3)]
NC = {lv: pd.read_csv(O + f"quick540_m3/{lv}/pi_NC_s24/drain_ep3000/episode_rows.csv").set_index("omega_id") for lv in NEW}
rows, miss = [], 0
for lv in NEW:
    nc = NC[lv].loc[OM]
    for label, nm, k in RUNS:
        for s in SEEDS:
            ps = [O + f"quick540_m3/{lv}/{nm}_s{s}/drain_ep{e}/episode_rows.csv" for e in (2000, 2500, 3000)]
            if not all(os.path.exists(p) for p in ps): miss += 1; print("MISSING", lv, label, k, s); continue
            xs = [pd.read_csv(p).set_index("omega_id") for p in ps]
            f = lambda c: np.mean([x.loc[OM, c].mean() for x in xs])
            rows.append(dict(model=lv, method=label, w=k, seed=s, split="val", eff=np.mean([(x.loc[OM].network_return / nc.network_return).mean() for x in xs]),
                             viol=f("violations_total"), violators=f("violators_total"), arrivals=f("red_arrivals"), mean_p=f("viol_mean_p"),
                             slow=f("violation_vehicle_slowdowns"), veh_wait=f("veh_wait_mean_s"), ped_wait=f("ped_wait_mean_s")))
old = pd.read_csv(O + "agg_m2_seeds.csv"); old = old[(old.split == "val") & old.model.isin(["old", "m2A"])]
df = pd.concat([old, pd.DataFrame(rows)], ignore_index=True); df.to_csv(O + "agg_m3_seeds.csv", index=False); print("missing", miss)
sel = pd.read_csv(O + "agg_m2_selected.csv"); P = sel[(sel.model == "old") & (sel.split == "val") & (sel.method != "pi_NC")].set_index("method").w.astype(int)
ORDER = [BASE] + [m for m, _ in M] + ["Sen welfare", "MAPPO"]
out = []
for lv in ("old", "m2A") + NEW:
    if lv in NEW:
        n_ = NC[lv].loc[OM]
        out.append(dict(model=lv, method="pi_NC", w=0, eff=1.0, viol=n_.violations_total.mean(), violators=n_.violators_total.mean(), arrivals=n_.red_arrivals.mean(), mean_p=n_.viol_mean_p.mean(), slow=n_.violation_vehicle_slowdowns.mean()))
    b = df[(df.model == lv) & (df.method == BASE)].set_index("seed")
    for label in ORDER:
        d = df[(df.model == lv) & (df.method == label) & (df.w == P[label])].set_index("seed")
        de, dv = d.eff - b.eff, d.viol - b.viol; n = len(d)
        r = dict(model=lv, method=label, w=int(P[label]), n=n, eff=d.eff.mean(), eff_se=d.eff.std() / n ** .5, viol=d.viol.mean(), viol_se=d.viol.std() / n ** .5,
                 d_eff=de.mean(), d_eff_se=de.std() / n ** .5, eff_better=int((de < 0).sum()), d_viol=dv.mean(), d_viol_se=dv.std() / n ** .5, viol_better=int((dv < 0).sum()))
        if lv in NEW: r.update(violators=d.violators.mean(), arrivals=d.arrivals.mean(), mean_p=d.mean_p.mean(), slow=d.slow.mean(), ped_wait=d.ped_wait.mean(), veh_wait=d.veh_wait.mean())
        out.append(r)
S = pd.DataFrame(out); S.to_csv(O + "agg_m3_selected.csv", index=False)
pd.set_option("display.width", 250)
for lv in ("old", "m2A") + NEW: print(lv); print(S[S.model == lv].drop(columns=["model"]).dropna(axis=1, how="all").round(3).to_string(index=False))
if len(sys.argv) > 1:
    t = df[df.model.isin(NEW)].groupby(["model", "method", "w"], sort=False)[["eff", "viol", "violators", "mean_p"]].mean().round(3); print(t.to_string())
ink, sub, grid, blue, grey = "#191919", "#666666", "#e6e6e6", "#257de0", "#8c8c8c"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": grid, "axes.labelcolor": sub, "xtick.color": sub, "ytick.color": sub})
fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=150)
for a, (lv, ttl) in zip(ax, [("old", "Model 1 (violation rises with waiting)"), ("m2A", "Model 2 (on arrival + group size + following)"), ("m3", "Model 3 (Hong Kong: expected time to green + red time)")]):
    d = S[(S.model == lv) & (S.method != "pi_NC")]; b = d[d.method == BASE].iloc[0]
    a.axvline(b.eff, color=grid, lw=1.2, zorder=1); a.axhline(b.viol, color=grid, lw=1.2, zorder=1)
    for _, r in d.iterrows():
        c = ink if r.method == BASE else grey if r.method in ("MAPPO", "Sen welfare") else blue
        a.errorbar(r.eff, r.viol, xerr=r.eff_se, yerr=r.viol_se, fmt="D" if r.method == BASE else "s" if c == grey else "o", ms=8, color=c, mec="white", mew=1.5, ecolor=c, elinewidth=0.7, zorder=3)
        a.annotate(r.method, (r.eff, r.viol), textcoords="offset points", xytext=(8, 6), fontsize=8.5, color=ink)
    a.set_title(ttl, loc="left", fontsize=10.5, color=ink); a.set_xlabel("Efficiency R / R_NC (lower is better)"); a.set_ylabel("Pedestrian violations per episode (lower is better)")
    a.grid(color=grid, lw=0.5, alpha=0.6); a.set_axisbelow(True); a.margins(x=0.12, y=0.1)
    for s_ in ("top", "right"): a.spines[s_].set_visible(False)
fig.text(0.01, 0.005, "Black diamond: linear-wait baseline; blue: baseline + fairness term; grey squares: references. Mean of 8 training seeds, bars ±1 s.e. Validation episodes 40–44. "
         "Lower-left is better; grey lines mark the baseline.", fontsize=7.5, color=sub)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("/tmp/fairness_m3_val.png")
