# Net efficiency of the 12-24 retrained policies: (person waiting time in the window + PEN seconds per pedestrian violation)
# / the same under pi_NC, same violation model and episodes.  Person waiting time = -network_return * 5 s.  PEN default 5 s.
# usage: python agg_w15_net.py [PEN ...]
import sys, numpy as np, pandas as pd
O = "/home/ucemdc3/sumo-rl/outputs/"; Q = O + "quick540_w15/"; SEEDS = tuple(range(24, 32)); LV = ("m1", "m2", "m3", "m4")
PENS = [float(a) for a in sys.argv[1:]] or [5.0]
M = [("Sufficiency", "lwsuffperson_k"), ("Suff. line 30", "lwsuffperson_p30k"), ("Suff. line 50", "lwsuffperson_p50k"), ("Equal (Jain)", "lwequalperson_k"),
     ("Threshold 120 s", "lwthreshperson_k"), ("Proportional", "lwpropperson_k"), ("Bounded sacrifice", "lwsacinter_k")]
RUNS = [("MAPPO", "gutilperson", 0), ("Sen welfare", "gsenperson", 0)] + [(l, f"{b}{k}", k) for l, b in M for k in (1, 2, 3)]
SPL = {"val": list(range(40, 45)), "test": list(range(45, 50))}
rows = []
for lv in LV:
    nc = pd.read_csv(Q + f"{lv}/pi_NC_s24/drain_ep3000/episode_rows.csv").set_index("omega_id")
    for label, nm, k in RUNS:
        for s in SEEDS:
            xs = [pd.read_csv(Q + f"{lv}/{nm}_s{s}/drain_ep{e}/episode_rows.csv").set_index("omega_id") for e in (2000, 2500, 3000)]
            for sp, om in SPL.items():
                r = dict(model=lv, split=sp, method=label, w=k, seed=s, viol=np.mean([x.loc[om].violations_total.mean() for x in xs]))
                for p in [0.0] + PENS:
                    c = lambda x: -5 * x.loc[om].network_return + p * x.loc[om].violations_total
                    r[f"net{p:g}"] = np.mean([(c(x) / c(nc)).mean() for x in xs])
                rows.append(r)
D = pd.DataFrame(rows); D.to_csv(O + "agg_w15_net_seeds.csv", index=False)
cols = [c for c in D.columns if c.startswith("net")]
S = D.groupby(["split", "method", "w", "seed"], sort=False)[cols + ["viol"]].mean().reset_index()      # mean over the four violation models
G = S.groupby(["split", "method", "w"], sort=False)
A = G[cols + ["viol"]].mean().join(G[cols].sem().add_suffix("_se")).reset_index(); A.to_csv(O + "agg_w15_net.csv", index=False)
pd.set_option("display.width", 250)
B = S[S.method == "MAPPO"].set_index(["split", "seed"])
for sp in SPL:
    a = A[A.split == sp].drop(columns="split").copy()
    for p in PENS:
        c = f"net{p:g}"; d = []
        for m, w in zip(a.method, a.w):
            x = S[(S.split == sp) & (S.method == m) & (S.w == w)].set_index("seed")[c] - B.loc[sp][c]; d.append((x.mean(), x.sem(), int((x < 0).sum())))
        a[f"d{p:g}"], a[f"d{p:g}_se"], a[f"better{p:g}"] = zip(*d)
    print(f"== {sp}: mean over violation models 1-4, 8 seeds; d = difference to MAPPO paired by seed"); print(a.round(3).to_string(index=False))
print("== per model, net at the first PEN"); c = f"net{PENS[0]:g}"
print(D.pivot_table(index=["method", "w"], columns=["split", "model"], values=c, sort=False).round(3).to_string())
