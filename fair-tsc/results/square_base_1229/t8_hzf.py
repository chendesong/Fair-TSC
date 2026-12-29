import os, numpy as np, pandas as pd
Q = os.path.expanduser("~/sumo-rl/outputs/b40_hzf/")
M = [("Square+log 200%", "lwptotperson_p200"), ("Linear+log 20%", "gptotperson_qp20"), ("Pure efficiency", "gptotperson_q0"), ("Square waiting", "gutilperson"),
     ("Sen", "gsenperson"), ("Sufficiency", "lwsuffperson_k1"), ("Jain", "lwequalperson_k3"), ("Max-min", "lwmaxminperson_k1")]
def load(lv, nm):
    xs = []
    for s in range(24, 32):
        for e in (2000, 2500, 3000):
            f = Q + f"test/{lv}/{nm}_s{s}/drain_ep{e}/episode_rows.csv"
            if os.path.exists(f): xs.append(pd.read_csv(f).set_index("omega_id"))
    return xs
pd.set_option("display.width", 250)
for lv in ("m0", "m8"):
    ref = load(lv, "gptotperson_q0"); base = pd.concat([x.network_return for x in ref], axis=1).mean(axis=1)
    rows = []
    for lab, nm in M:
        xs = load(lv, nm); r = dict(method=lab, n=len(xs), nscen=len(xs[0]), x0=str(sorted(xs[0].x0.unique())))
        f = lambda c: np.mean([x[c].mean() for x in xs])
        r["eff"] = np.mean([(x.network_return / base.loc[x.index]).mean() for x in xs])
        r["viol"] = f("violations_total"); r["rlr"] = f("veh_red_runs_total"); r["rlr1000"] = f("veh_red_runs_per_1000")
        r["veh"] = f("veh_wait_mean_s"); r["ped"] = f("ped_wait_mean_s")
        rows.append(r)
    D = pd.DataFrame(rows).set_index("method"); print("==", lv); print(D.round(3).to_string())
    P = D.drop(columns=["n", "nscen", "x0"]); print((100 * P / P.loc["Pure efficiency"]).round(0).to_string())
O = os.path.expanduser("~/sumo-rl/outputs/")
for sc in ("b40_free", "b40_hzf"):
    out = {}
    for lab, nm in (("pure", "gptotperson_q0"), ("square", "gutilperson")):
        I = pd.concat([pd.read_csv(O + f"{sc}/test/m0/{nm}_s{s}/drain_ep{e}/intersection_rows.csv") for s in range(24, 32) for e in (2000, 2500, 3000)])
        I = I[I.x0 == 1]; out[lab] = I.groupby("agent").person_queue_mean.mean()
    D = pd.DataFrame(out); D["diff"] = D.square - D.pure; D = D.sort_values("pure", ascending=False)
    print(sc, "sum pure %.1f square %.1f gap %.1f; top3 by pure share of gap %.0f%%" % (D.pure.sum(), D.square.sum(), D["diff"].sum(), 100 * D["diff"].head(3).sum() / D["diff"].sum()))
    print(D.round(1).head(6).T.to_string())
