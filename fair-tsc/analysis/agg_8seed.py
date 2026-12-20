# Fairness comparison, 8 training seeds (24-31), three violation models at evaluation (12-20).
# old = mixed (training model), tfA = two-feature Strasbourg level, tfB = two-feature with 14.3 % immediate when alone.
# Weight per method chosen on omegas 40-44 under the old model (mean of efficiency / MAPPO and violations / MAPPO); reported on 45-49.
import numpy as np, pandas as pd, os, sys, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = "/home/ucemdc3/sumo-rl/outputs/"
SEEDS = tuple(range(24, 32)); LV = ("old", "tfA", "tfB"); SPL = {"val": list(range(40, 45)), "test": list(range(45, 50))}
M = [("MAPPO", "mappo", (0,)), ("Linear wait", "gutilperson", (1,)), ("Squared wait", "gobjsqperson", (1, 2, 3)), ("Sufficiency", "gsuffperson", (1, 2, 3)),
     ("Equal (Jain)", "gequalperson", (1, 2, 3)), ("Threshold 120 s", "gthreshperson", (1, 2, 3)), ("Bounded sacrifice", "gsacinter", (1, 2, 3)),
     ("Proportional", "gpropperson", (1, 2, 3)), ("Sen welfare", "gsenperson", (1,))]
def path(lv, base, k, s, e):
    nm = base if k == 0 else f"{base}_w{k}"
    if lv == "old" and s < 28:
        tag = "g2o" if base in ("mappo", "gobjsqperson") else "g3"
        return O + f"quick540_{tag}/val_mixed_{'mappo_w0' if k == 0 else nm}_s{s}/drain_ep{e}/episode_rows.csv"
    return O + f"quick540_tf/{lv}/{nm}_s{s}/drain_ep{e}/episode_rows.csv"
NC = {"old": O + "nc_ref_fz2n_mixed/eval_drain10/episode_rows.csv", "tfA": O + "quick540_tf/tfA/pi_NC_s24/drain_ep3000/episode_rows.csv", "tfB": O + "quick540_tf/tfB/pi_NC_s24/drain_ep3000/episode_rows.csv"}
NC = {k: pd.read_csv(v).set_index("omega_id") for k, v in NC.items()}
rows, miss = [], 0
for lv in LV:
    for label, base, ws in M:
        for k in ws:
            for s in SEEDS:
                ps = [path(lv, base, k, s, e) for e in (2000, 2500, 3000)]
                if not all(os.path.exists(p) for p in ps): miss += 1; print("MISSING", lv, label, k, s); continue
                xs = [pd.read_csv(p).set_index("omega_id") for p in ps]
                for sp, om in SPL.items():
                    nc = NC[lv].loc[om]
                    rows.append(dict(model=lv, method=label, w=k, seed=s, split=sp, eff=np.mean([(x.loc[om].network_return / nc.network_return).mean() for x in xs]),
                                     viol=np.mean([x.loc[om].violations_total.mean() for x in xs]), veh_wait=np.mean([x.loc[om].veh_wait_mean_s.mean() for x in xs]),
                                     ped_wait=np.mean([x.loc[om].ped_wait_mean_s.mean() for x in xs])))
df = pd.DataFrame(rows); df.to_csv(O + "agg_8seed_seeds.csv", index=False); print("missing", miss)
t = df.groupby(["model", "method", "w", "split"], sort=False)[["eff", "viol"]].mean().reset_index()
def pick(lv):
    v = t[(t.model == lv) & (t.split == "val")].copy(); m0 = v[v.method == "MAPPO"].iloc[0]
    v["score"] = (v.eff / m0.eff + v.viol / m0.viol) / 2
    return v.loc[v.groupby("method", sort=False).score.idxmin()].set_index("method").w
P = {lv: pick(lv) for lv in LV}; print("chosen weight per model:"); print(pd.DataFrame(P).T.to_string())
out = []
for lv in LV:
    for sp in SPL:
        out.append(dict(model=lv, split=sp, method="pi_NC", w=0, eff=1.0, viol=NC[lv].loc[SPL[sp]].violations_total.mean()))
        m0 = df[(df.model == lv) & (df.method == "MAPPO") & (df.split == sp)].set_index("seed")
        for label, *_ in M:
            d = df[(df.model == lv) & (df.method == label) & (df.w == P["old"][label]) & (df.split == sp)].set_index("seed")
            de, dv = d.eff - m0.eff, d.viol - m0.viol; n = len(d)
            out.append(dict(model=lv, split=sp, method=label, w=int(P["old"][label]), n=n, eff=d.eff.mean(), eff_se=d.eff.std() / n ** .5, viol=d.viol.mean(), viol_se=d.viol.std() / n ** .5,
                            veh_wait=d.veh_wait.mean(), ped_wait=d.ped_wait.mean(), d_eff=de.mean(), d_eff_se=de.std() / n ** .5, eff_better=int((de < 0).sum()),
                            d_viol=dv.mean(), d_viol_se=dv.std() / n ** .5, viol_better=int((dv < 0).sum())))
S = pd.DataFrame(out); S.to_csv(O + "agg_8seed_selected.csv", index=False)
pd.set_option("display.width", 250)
for sp in SPL:
    print("==", sp)
    for lv in LV: print(lv); print(S[(S.model == lv) & (S.split == sp)].drop(columns=["model", "split"]).round(3).to_string(index=False))
if len(sys.argv) > 1: print(t.pivot_table(index=["method", "w"], columns=["model", "split"], values=["eff", "viol"], sort=False).round(3).to_string())
ink, sub, grid, blue = "#191919", "#666666", "#e6e6e6", "#257de0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": grid, "axes.labelcolor": sub, "xtick.color": sub, "ytick.color": sub})
fig, ax = plt.subplots(1, 3, figsize=(16.5, 5.4), dpi=150)
for a, (lv, ttl) in zip(ax, [("old", "Old model (violation rises with waiting)"), ("tfA", "Two-feature model, Strasbourg level"), ("tfB", "Two-feature model, 14.3% immediate (Yang 2015 level)")]):
    d = S[(S.model == lv) & (S.split == "test") & (S.method != "pi_NC")]; m0 = d[d.method == "MAPPO"].iloc[0]
    a.axvline(m0.eff, color=grid, lw=1.2, zorder=1); a.axhline(m0.viol, color=grid, lw=1.2, zorder=1)
    for _, r in d.iterrows():
        c = ink if r.method == "MAPPO" else blue
        a.errorbar(r.eff, r.viol, xerr=r.eff_se, yerr=r.viol_se, fmt="D" if r.method == "MAPPO" else "o", ms=8, color=c, mec="white", mew=1.5, ecolor=c, elinewidth=0.7, zorder=3)
        a.annotate(r.method, (r.eff, r.viol), textcoords="offset points", xytext=(8, 6), fontsize=8.5, color=ink)
    a.set_title(ttl, loc="left", fontsize=10.5, color=ink); a.set_xlabel("Efficiency R / R_NC (lower is better)"); a.set_ylabel("Pedestrian violations per episode (lower is better)")
    a.grid(color=grid, lw=0.5, alpha=0.6); a.set_axisbelow(True); a.margins(x=0.12, y=0.1)
    for s_ in ("top", "right"): a.spines[s_].set_visible(False)
fig.text(0.01, 0.005, "Points: mean of 8 training seeds; bars: ±1 s.e. Held-out episodes 45–49. Weight of each fairness term chosen on episodes 40–44 under the old model. Lower-left is better; grey lines mark MAPPO.", fontsize=7.5, color=sub)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("/tmp/fairness_8seed.png")
