# 12-25 rerun (trained on the 40 training scenarios, no violations of any kind in training; no pi_NC).
# Efficiency = network return (total person waiting, control window) / the same under MAPPO in the same scenario and level,
#              MAPPO = mean over its seeds and checkpoints; lower is better, MAPPO = 1.
# Weight of each term chosen on validation (scenarios 40-49, no violations, high and low pooled): lowest efficiency ratio.
# Test (scenarios 50-81) reported per flow level: m0 no pedestrian violations, m1-m4 violation models 1-4.
import os, sys, numpy as np, pandas as pd
O = os.path.expanduser("~/sumo-rl/outputs/"); Q = os.environ.get("QDIR", O + "quick540_b40").rstrip("/") + "/"
SEEDS = tuple(int(s) for s in os.environ.get("SEEDS", "24 25 26 27 28 29 30 31").split()); EPS = tuple(os.environ.get("EPS", "2000 2500 3000").split())
OUT = os.environ.get("AGG_OUT", O + "agg_b40")
JOBS = [("val", "m0"), ("test", "m0"), ("test", os.environ.get("AGG_MODEL", "m8"))]   # 12-26: only violation model 4 is reported
M = [("Sufficiency 60 s", "lwsuffperson_k"), ("Equal (Jain)", "lwequalperson_k"), ("Max-min", "lwmaxminperson_k")]   # 12-27: FIT and the pure-log run are no longer reported
RUNS = [("MAPPO", "gutilperson", 0), ("Queue (pure efficiency)", "gptotperson_q0", 0), ("Sen welfare", "gsenperson", 0)] + [("Violations in reward", "gptotperson_vr100", 100), ("Queue, violations in training", "gptotperson_vr0", 0)] + [(l, f"{b}{k}", k) for l, b in M for k in (1, 2, 3)]
# 12-27: the two log methods are listed by weight in percent of the base (w = percent); sweep runs: names ..._p<percent> and ..._qp<percent>
SQLOG, LINLOG = "Square + log total wait", "Linear + log total wait"
RUNS += [(SQLOG, f"lwptotperson_k{k}", p) for k, p in ((1, 10), (2, 30), (3, 100), (4, 300), (5, 1000))] + [(SQLOG, f"lwptotperson_p{p}", p) for p in (100, 150, 200, 250, 400, 500, 700)]
RUNS += [(LINLOG, f"gptotperson_ql{k}", p) for k, p in ((1, 30), (2, 100), (3, 300))] + [(LINLOG, f"gptotperson_qp{p}", p) for p in (10, 20, 40, 50, 60, 70, 80, 90, 100)]
RUNS.sort(key=lambda r: (r[0] in (SQLOG, LINLOG), r[0] if r[0] in (SQLOG, LINLOG) else "", r[2] if r[0] in (SQLOG, LINLOG) else 0))
def load(sp, lv, nm, s, e):
    f = Q + f"{sp}/{lv}/{nm}_s{s}/drain_ep{e}/episode_rows.csv"
    return pd.read_csv(f).set_index("omega_id") if os.path.exists(f) else None
rows, missing = [], []
for sp, lv in JOBS:
    ref = [x for x in (load(sp, lv, "gutilperson", s, e) for s in SEEDS for e in EPS) if x is not None]
    if not ref: print(f"SKIPPED {sp} {lv}: no MAPPO evaluation"); continue
    base = pd.concat([x.network_return for x in ref], axis=1).mean(axis=1)
    grp = {f"{sp}_{'high' if x == 1 else 'low'}": list(g.index) for x, g in ref[0].groupby("x0")}
    for label, nm, k in RUNS:
        for s in SEEDS:
            xs = [load(sp, lv, nm, s, e) for e in EPS]
            if any(x is None or len(x) < len(base) for x in xs): missing.append(f"{sp}/{lv}/{nm}_s{s}"); continue
            for g, om in grp.items():
                f = lambda c: np.mean([x.loc[om, c].mean() for x in xs])
                rows.append(dict(split=g, model=lv, method=label, w=k, seed=s, eff=np.mean([(x.loc[om].network_return / base.loc[om]).mean() for x in xs]),
                                 viol=f("violations_total"), ped_wait=f("ped_wait_mean_s"), veh_wait=f("veh_wait_mean_s")))
if missing: print(f"MISSING {len(missing)} evaluations:", " ".join(missing[:40]))
D = pd.DataFrame(rows); D.to_csv(OUT + "_seeds.csv", index=False)
pd.set_option("display.width", 300)
G = D.groupby(["method", "w", "split", "model"], sort=False)
A = G[["eff", "viol", "ped_wait", "veh_wait"]].mean().join(G.eff.sem().rename("eff_se")).join(G.viol.sem().rename("viol_se")).join(G.eff.size().rename("seeds")).reset_index()
A.to_csv(OUT + ".csv", index=False)
for c in ("eff", "viol", "ped_wait"):
    print(f"== {c}, all weights"); print(A.pivot_table(index=["method", "w"], columns=["split", "model"], values=c, sort=False).round(3 if c == "eff" else 1).to_string())
v = A[A.split.str.startswith("val")].groupby(["method", "w"], sort=False).eff.mean().reset_index()
P = {m: int(g.loc[g.eff.idxmin(), "w"]) for m, g in v.groupby("method", sort=False)}
print("== chosen weight (validation, no violations, high and low pooled, lowest efficiency ratio):", P)
B = D[D.method == "MAPPO"].set_index(["split", "model", "seed"])
for sp in ("test_high", "test_low"):
    for lv in [l for s, l in JOBS if s == "test" and ((D.split == sp) & (D.model == l)).any()]:
        r = []
        for m in P:
            d = D[(D.split == sp) & (D.model == lv) & (D.method == m) & (D.w == P[m])].set_index("seed")
            if d.empty: continue
            b = B.loc[sp, lv]; de, dv = (d.eff - b.eff).dropna(), (d.viol - b.viol).dropna()
            r.append(dict(method=m, w=P[m], eff=d.eff.mean(), eff_se=d.eff.sem(), viol=d.viol.mean(), d_eff=de.mean(), d_eff_se=de.sem(), eff_better=int((de < 0).sum()),
                          d_viol=dv.mean(), d_viol_se=dv.sem(), viol_fewer=int((dv < 0).sum()), ped_wait=d.ped_wait.mean(), veh_wait=d.veh_wait.mean()))
        print(f"== {sp} {lv} (differences are to MAPPO, paired by seed)"); print(pd.DataFrame(r).sort_values("eff").round(3).to_string(index=False))
