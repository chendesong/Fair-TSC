# All-flow rerun (policies trained on the 40 training scenarios, high + low flow; no pedestrian violations in training):
# efficiency and pedestrian violations on validation (scenarios 40-49) and test (50-81), reported per flow level,
# 8 seeds, checkpoints 2000 / 2500 / 3000 averaged.
# Efficiency = network return / the same under the all-flow pi_NC (same level, same scenario), mean over scenarios; lower is better.
# m0 no pedestrian violations, m1-m4 violation models 1-4.
# Weight per term is chosen on validation only (m0, high and low pooled: lowest efficiency ratio); test is read at that weight.
import os, sys, numpy as np, pandas as pd
O = os.path.expanduser("~/sumo-rl/outputs/"); Q = O + "quick540_a40/"; SEEDS = tuple(range(24, 32)); LV = ("m0", "m1", "m2", "m3", "m4"); EPS = (2000, 2500, 3000)
M = [("Sufficiency", "lwsuffperson_k"), ("Sufficiency line 30", "lwsuffperson_p30k"), ("Sufficiency line 50", "lwsuffperson_p50k"),
     ("Bounded sacrifice", "lwsacinter_k"), ("Proportional", "lwpropperson_k"), ("Equal (Jain)", "lwequalperson_k"),
     ("Threshold 120 s", "lwthreshperson_k"), ("Max-min", "lwmaxminperson_k"), ("FIT", "gfitperson_k")]
RUNS = [("MAPPO", "gutilperson", 0), ("Sen welfare", "gsenperson", 0), ("VF-MAPPO (paper)", "gutilpersonvf_vf", 0), ("VF-MAPPO (code)", "gutilpersonvf_vfr", 0)]
RUNS += [(l, f"{b}{k}", k) for l, b in M for k in (1, 2, 3)]
def load(lv, nm, s, e):
    f = Q + f"{lv}/{nm}_s{s}/drain_ep{e}/episode_rows.csv"
    return pd.read_csv(f).set_index("omega_id") if os.path.exists(f) else None
rows, ncr, missing = [], [], []
for lv in LV:
    nc = load(lv, "pi_NC", 24, 3000)
    if nc is None: sys.exit(f"no pi_NC evaluation for {lv}")
    grp = {f"{sp}_{'high' if x == 1 else 'low'}": list(g.index) for (sp, x), g in nc.groupby(["split", "x0"])}
    for sp, om in grp.items():
        ncr.append(dict(model=lv, split=sp, n=len(om), viol=nc.loc[om].violations_total.mean(), ped_wait=nc.loc[om].ped_wait_mean_s.mean(), veh_wait=nc.loc[om].veh_wait_mean_s.mean()))
    for label, nm, k in RUNS:
        for s in SEEDS:
            xs = [load(lv, nm, s, e) for e in EPS]
            if any(x is None or len(x) < len(nc) for x in xs): missing.append(f"{lv}/{nm}_s{s}"); continue
            for sp, om in grp.items():
                f = lambda c: np.mean([x.loc[om, c].mean() for x in xs])
                rows.append(dict(model=lv, split=sp, method=label, w=k, seed=s, eff=np.mean([(x.loc[om].network_return / nc.loc[om].network_return).mean() for x in xs]),
                                 viol=f("violations_total"), ped_wait=f("ped_wait_mean_s"), veh_wait=f("veh_wait_mean_s"), T_inter=f("T_inter")))
if missing: print(f"MISSING {len(missing)} evaluations:", " ".join(missing[:40]))
D = pd.DataFrame(rows); D.to_csv(O + "agg_a40_seeds.csv", index=False)
pd.set_option("display.width", 300)
print("pi_NC"); print(pd.DataFrame(ncr).round(1).to_string(index=False))
G = D.groupby(["method", "w", "model", "split"], sort=False)
A = G[["eff", "viol", "ped_wait", "veh_wait"]].mean().join(G.eff.sem().rename("eff_se")).join(G.viol.sem().rename("viol_se")).join(G.eff.size().rename("seeds")).reset_index()
A.to_csv(O + "agg_a40.csv", index=False)
for c in ("eff", "viol"):
    print(f"== {c}, all weights"); print(A.pivot_table(index=["method", "w"], columns=["split", "model"], values=c, sort=False).round(3 if c == "eff" else 1).to_string())
v = A[(A.model == "m0") & A.split.str.startswith("val")].groupby(["method", "w"], sort=False).eff.mean().reset_index()
P = {m: int(g.loc[g.eff.idxmin(), "w"]) for m, g in v.groupby("method", sort=False)}
print("== chosen weight (m0 validation, high and low pooled, lowest efficiency ratio):", P)
B = D[D.method == "MAPPO"].set_index(["model", "split", "seed"])
for sp in sorted(D.split.unique()):
    for lv in LV:
        r = []
        for m in P:
            d = D[(D.model == lv) & (D.split == sp) & (D.method == m) & (D.w == P[m])].set_index("seed"); b = B.loc[lv, sp]; de, dv = (d.eff - b.eff).dropna(), (d.viol - b.viol).dropna()
            r.append(dict(method=m, w=P[m], eff=d.eff.mean(), eff_se=d.eff.sem(), viol=d.viol.mean(), d_eff=de.mean(), d_eff_se=de.sem(), eff_better=int((de < 0).sum()),
                          d_viol=dv.mean(), d_viol_se=dv.sem(), viol_fewer=int((dv < 0).sum()), ped_wait=d.ped_wait.mean(), veh_wait=d.veh_wait.mean()))
        print(f"== {sp} {lv} (differences are to MAPPO, paired by seed)"); print(pd.DataFrame(r).sort_values("eff").round(3).to_string(index=False))
