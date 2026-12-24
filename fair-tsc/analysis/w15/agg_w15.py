# 12-24 retrained policies (reward = waiting-time sum, vehicle 1.5; no pedestrian violations in training):
# efficiency and pedestrian violations, validation episodes 40-44 and held-out 45-49, 8 seeds, checkpoints 2000 / 2500 / 3000.
# Efficiency = sum of person queue (= total person waiting time / 5 s) / the same under the retrained pi_NC, same level and episodes.
# m0 no pedestrian violations, m1-m4 violation models 1-4.  Weight per term chosen on m0 validation: lowest efficiency ratio.
import numpy as np, pandas as pd
O = "/home/ucemdc3/sumo-rl/outputs/"; Q = O + "quick540_w15/"; SEEDS = tuple(range(24, 32)); LV = ("m0", "m1", "m2", "m3", "m4")
M = [("Sufficiency", "lwsuffperson_k"), ("Equal (Jain)", "lwequalperson_k"), ("Threshold 120 s", "lwthreshperson_k"), ("Proportional", "lwpropperson_k"),
     ("Bounded sacrifice", "lwsacinter_k"), ("Sufficiency line 30", "lwsuffperson_p30k"), ("Sufficiency line 50", "lwsuffperson_p50k")]
RUNS = [("MAPPO", "gutilperson", 0), ("Sen welfare", "gsenperson", 0)] + [(l, f"{b}{k}", k) for l, b in M for k in (1, 2, 3)]
SPL = {"val": list(range(40, 45)), "test": list(range(45, 50))}
rows, ncr = [], []
for lv in LV:
    nc = pd.read_csv(Q + f"{lv}/pi_NC_s24/drain_ep3000/episode_rows.csv").set_index("omega_id")
    for sp, om in SPL.items():
        ncr.append(dict(model=lv, split=sp, viol=nc.loc[om].violations_total.mean(), ped_wait=nc.loc[om].ped_wait_mean_s.mean(), veh_wait=nc.loc[om].veh_wait_mean_s.mean()))
    for label, nm, k in RUNS:
        for s in SEEDS:
            xs = [pd.read_csv(Q + f"{lv}/{nm}_s{s}/drain_ep{e}/episode_rows.csv").set_index("omega_id") for e in (2000, 2500, 3000)]
            for sp, om in SPL.items():
                f = lambda c: np.mean([x.loc[om, c].mean() for x in xs])
                rows.append(dict(model=lv, split=sp, method=label, w=k, seed=s, eff=np.mean([(x.loc[om].network_return / nc.loc[om].network_return).mean() for x in xs]),
                                 viol=f("violations_total"), ped_wait=f("ped_wait_mean_s"), veh_wait=f("veh_wait_mean_s"), T_inter=f("T_inter")))
D = pd.DataFrame(rows); D.to_csv(O + "agg_w15_seeds.csv", index=False)
pd.set_option("display.width", 250)
print("pi_NC"); print(pd.DataFrame(ncr).round(1).to_string(index=False))
G = D.groupby(["method", "w", "model", "split"], sort=False)
A = G[["eff", "viol", "ped_wait", "veh_wait"]].mean().join(G.eff.sem().rename("eff_se")).join(G.viol.sem().rename("viol_se")).reset_index()
A.to_csv(O + "agg_w15.csv", index=False)
for c in ("eff", "viol"):
    print(f"== {c}, all weights"); print(A.pivot_table(index=["method", "w"], columns=["split", "model"], values=c, sort=False).round(3 if c == "eff" else 1).to_string())
v = A[(A.model == "m0") & (A.split == "val")]; P = {m: int(g.loc[g.eff.idxmin(), "w"]) for m, g in v.groupby("method")}
print("== chosen weight (m0 validation, lowest efficiency ratio):", P)
S = A[[P[m] == w for m, w in zip(A.method, A.w)]]
B = D[D.method == "MAPPO"].set_index(["model", "split", "seed"])
for sp in SPL:
    for lv in LV:
        r = []
        for m in P:
            d = D[(D.model == lv) & (D.split == sp) & (D.method == m) & (D.w == P[m])].set_index("seed"); b = B.loc[lv, sp]; de, dv = d.eff - b.eff, d.viol - b.viol
            r.append(dict(method=m, w=P[m], eff=d.eff.mean(), eff_se=d.eff.sem(), viol=d.viol.mean(), d_eff=de.mean(), d_eff_se=de.sem(), eff_better=int((de < 0).sum()),
                          d_viol=dv.mean(), d_viol_se=dv.sem(), viol_fewer=int((dv < 0).sum()), ped_wait=d.ped_wait.mean(), veh_wait=d.veh_wait.mean()))
        print(f"== {sp} {lv} (differences are to MAPPO, paired by seed)"); print(pd.DataFrame(r).sort_values("eff").round(3).to_string(index=False))
