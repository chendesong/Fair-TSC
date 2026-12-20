import pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = "/home/ucemdc3/sumo-rl/outputs/"; T = pd.read_csv(O + "agg_tf_test.csv")
ink, sub, grid, blue = "#191919", "#666666", "#e6e6e6", "#257de0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": grid, "axes.labelcolor": sub, "xtick.color": sub, "ytick.color": sub})
fig, ax = plt.subplots(1, 3, figsize=(16, 5.2), dpi=150)
OFF = {("old", "Squared wait"): ((-8, -15), "right"), ("tfA", "Squared wait"): ((-8, -15), "right"), ("tfB", "Squared wait"): ((-8, -15), "right"),
       ("old", "Proportional"): ((8, 8), "left"), ("old", "Linear wait"): ((8, -14), "left"), ("tfA", "Linear wait"): ((8, -14), "left"), ("tfB", "Linear wait"): ((8, -14), "left")}
for a, (k, ttl) in zip(ax, [("old", "Old model (violation rises with waiting)"), ("tfA", "Two-feature model, Strasbourg level"), ("tfB", "Two-feature model, 14.3% immediate (Yang 2015 level)")]):
    d = T[T.method != "pi_NC"]; m0 = d[d.method == "MAPPO"].iloc[0]
    a.axvline(m0[k + "_eff"], color=grid, lw=1.2, zorder=1); a.axhline(m0[k + "_viol"], color=grid, lw=1.2, zorder=1)
    for _, r in d.iterrows():
        c = ink if r.method == "MAPPO" else blue
        a.plot(r[k + "_eff"], r[k + "_viol"], "D" if r.method == "MAPPO" else "o", ms=8, color=c, mec="white", mew=1.5, zorder=3)
        off, ha = OFF.get((k, r.method), ((8, 5), "left"))
        a.annotate(r.method, (r[k + "_eff"], r[k + "_viol"]), textcoords="offset points", xytext=off, ha=ha, fontsize=8.5, color=ink)
    a.set_title(ttl, loc="left", fontsize=10.5, color=ink); a.set_xlabel("Efficiency R / R_NC (lower is better)"); a.set_ylabel("Pedestrian violations per episode (lower is better)")
    a.grid(color=grid, lw=0.5, alpha=0.6); a.set_axisbelow(True); a.margins(x=0.12, y=0.1)
    for s_ in ("top", "right"): a.spines[s_].set_visible(False)
fig.text(0.01, 0.005, "Same trained policies (4 seeds, weight chosen under the old model on episodes 40–44), evaluated on held-out episodes 45–49 under three violation models. Lower-left is better; grey lines mark MAPPO.", fontsize=7.5, color=sub)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("/tmp/fairness_violation_models.png")
