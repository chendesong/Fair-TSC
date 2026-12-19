import pandas as pd, numpy as np, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
df = pd.read_csv("/home/ucemdc3/sumo-rl/outputs/agg_obj_seeds.csv")
ink, sub, grid = "#191919", "#666666", "#e6e6e6"
COL = {"inter": "#257de0", "phase": "#e8710a", "person": "#1b9e77"}; MK = {"inter": "o", "phase": "s", "person": "^"}
NAME = {"inter": "Intersection", "phase": "Phase", "person": "Individual"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.edgecolor": grid, "axes.labelcolor": sub, "xtick.color": sub, "ytick.color": sub})
fig, ax = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)
for a, (sp, ttl) in zip(ax, [("val", "Selection episodes (40–44)"), ("test", "Held-out episodes (45–49)")]):
    d = df[df.split == sp]; g = d.groupby(["obj", "w"]); m = g[["eff", "violations_total"]].mean(); se = g[["eff", "violations_total"]].std() / 2
    mp = m.loc[("mappo", 0)]
    a.axvline(mp.eff, color=grid, lw=1, zorder=1); a.axhline(mp.violations_total, color=grid, lw=1, zorder=1)
    a.errorbar(mp.eff, mp.violations_total, xerr=se.loc[("mappo", 0)].eff, yerr=se.loc[("mappo", 0)].violations_total, fmt="D", ms=8, color=ink, ecolor=sub, elinewidth=1, zorder=4)
    a.annotate("MAPPO", (mp.eff, mp.violations_total), textcoords="offset points", xytext=(8, 8), fontsize=9, color=ink)
    for o in ("inter", "phase", "person"):
        for k in (1, 2, 3):
            r, s = m.loc[(o, k)], se.loc[(o, k)]
            a.errorbar(r.eff, r.violations_total, xerr=s.eff, yerr=s.violations_total, fmt=MK[o], ms=8, color=COL[o], mec="white", mew=1.5, ecolor=COL[o], elinewidth=0.8, alpha=0.95, zorder=3)
            a.annotate("w%d" % k, (r.eff, r.violations_total), textcoords="offset points", xytext=(7, -11), fontsize=8, color=sub)
        a.plot([], [], MK[o], ms=8, color=COL[o], mec="white", label=NAME[o])
    a.set_title(ttl, loc="left", fontsize=10.5, color=ink); a.set_xlabel("Efficiency R / R_NC (lower is better)"); a.set_ylabel("Pedestrian violations per episode (lower is better)")
    a.grid(color=grid, lw=0.5, alpha=0.6); a.set_axisbelow(True)
    for s_ in ("top", "right"): a.spines[s_].set_visible(False)
    a.annotate("better", xy=(0.03, 0.04), xytext=(0.14, 0.15), xycoords="axes fraction", fontsize=8, color=sub, arrowprops=dict(arrowstyle="->", color=sub, lw=0.8))
ax[0].legend(frameon=False, fontsize=9, loc="upper left", labelcolor=sub, title="Fairness object", title_fontsize=9)
fig.text(0.01, 0.005, "Squared-wait penalty at three objects, one shared weight scale (w1 < w2 < w3). Points: mean of 4 seeds; bars: ±1 s.e. Grey lines mark MAPPO.", fontsize=7.5, color=sub)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig("/tmp/object_selection.png")
