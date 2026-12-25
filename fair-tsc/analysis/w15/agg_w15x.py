# 12-25: w15 policies on validation (40-49) and test (50-81), no violations (m0) and violation model 4 (m4); high and low flow apart.
# Efficiency = sum of person queue / the same under pi_NC, same level and scenarios (lower is better); 8 seeds, checkpoints 2000 / 2500 / 3000.
# One setting per method: lowest efficiency ratio on validation under m4 (mean of the high and the low block); test is only reported.
import numpy as np, pandas as pd
O = "/home/ucemdc3/sumo-rl/outputs/"; Q = O + "quick540_w15/"; SEEDS = tuple(range(24, 32))
M = [("Sufficiency 40", "lwsuffperson_k", "mine"), ("Sufficiency 30", "lwsuffperson_p30k", "mine"), ("Sufficiency 50", "lwsuffperson_p50k", "mine"),
     ("Bounded sacrifice", "lwsacinter_k", "mine"), ("Equal (Jain)", "lwequalperson_k", "lit"), ("Threshold 120 s penalty", "lwthreshperson_k", "lit"),
     ("Proportional log-wait", "lwpropperson_k", "other"), ("Max-min", "lwmaxminperson_k", "lit"), ("FIT", "gfitperson_k", "lit")]
RUNS = [("MAPPO", "gutilperson", 0, "base"), ("Sen welfare", "gsenperson", 0, "mine"), ("VF-MAPPO paper", "gutilpersonvf_p", 0, "lit"), ("VF-MAPPO code", "gutilpersonvf_r", 0, "lit")]
RUNS += [(l, f"{b}{k}", k, g) for l, b, g in M for k in (1, 2, 3)]
GRP = {l: g for l, _, _, g in RUNS}
SPL = {"val_high": ("", range(40, 45)), "val_low": ("", range(45, 50)),
       "test_high": ("t", list(range(50, 58)) + list(range(66, 74))), "test_low": ("t", list(range(58, 66)) + list(range(74, 82)))}
rows, ncr = [], []
for lv in ("m0", "m4"):
    for sp, (suf, om) in SPL.items():
        om = list(om)
        nc = pd.read_csv(Q + f"{lv}{suf}/pi_NC_s24/drain_ep3000/episode_rows.csv").set_index("omega_id")
        ncr.append(dict(model=lv, split=sp, viol=nc.loc[om].violations_total.mean(), ped_wait=nc.loc[om].ped_wait_mean_s.mean(), veh_wait=nc.loc[om].veh_wait_mean_s.mean()))
        for label, nm, k, _ in RUNS:
            for s in SEEDS:
                xs = [pd.read_csv(Q + f"{lv}{suf}/{nm}_s{s}/drain_ep{e}/episode_rows.csv").set_index("omega_id") for e in (2000, 2500, 3000)]
                f = lambda c: np.mean([x.loc[om, c].mean() for x in xs])
                rows.append(dict(model=lv, split=sp, method=label, w=k, seed=s, eff=np.mean([(x.loc[om].network_return / nc.loc[om].network_return).mean() for x in xs]),
                                 viol=f("violations_total"), ped_wait=f("ped_wait_mean_s"), veh_wait=f("veh_wait_mean_s")))
D = pd.DataFrame(rows); D.to_csv(O + "agg_w15x_seeds.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
print("pi_NC"); print(pd.DataFrame(ncr).round(1).to_string(index=False))
G = D.groupby(["method", "w", "model", "split"], sort=False)
A = G[["eff", "viol", "ped_wait", "veh_wait"]].mean().join(G.eff.sem().rename("eff_se")).reset_index()
A.to_csv(O + "agg_w15x.csv", index=False)
for c in ("eff", "viol"):
    print(f"== {c}, all settings"); print(A.pivot_table(index=["method", "w"], columns=["model", "split"], values=c, sort=False).round(3 if c == "eff" else 1).to_string())
v = A[(A.model == "m4") & A.split.isin(["val_high", "val_low"])].groupby(["method", "w"], sort=False).eff.mean().reset_index()
P = {m: int(g.loc[g.eff.idxmin(), "w"]) for m, g in v.groupby("method", sort=False)}
print("== chosen setting (m4 validation, lowest efficiency ratio):", P)
B = D[D.method == "MAPPO"].set_index(["model", "split", "seed"])
for lv in ("m4", "m0"):
    for sp in SPL:
        r = []
        for m in P:
            d = D[(D.model == lv) & (D.split == sp) & (D.method == m) & (D.w == P[m])].set_index("seed"); b = B.loc[lv, sp]; de = d.eff - b.eff
            r.append(dict(method=m, group=GRP[m], w=P[m], eff=d.eff.mean(), eff_se=d.eff.sem(), d_eff=de.mean(), d_eff_se=de.sem(), better_seeds=int((de < 0).sum()),
                          viol=d.viol.mean(), ped_wait=d.ped_wait.mean(), veh_wait=d.veh_wait.mean()))
        print(f"== {lv} {sp} (d_eff = difference to MAPPO, paired by seed)"); print(pd.DataFrame(r).sort_values("eff").round(3).to_string(index=False))
