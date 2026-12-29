import os, numpy as np, pandas as pd
Q = os.path.expanduser("~/sumo-rl/outputs/b40_free/")
M = [("Violations in reward (100)", "gptotperson_vr100"), ("Trained with violations, no penalty", "gptotperson_vr0"), ("Square+log 200%", "lwptotperson_p200"), ("Linear+log 20%", "gptotperson_qp20"), ("Pure efficiency", "gptotperson_q0"), ("MAPPO (square)", "gutilperson"),
     ("Sen", "gsenperson"), ("Sufficiency", "lwsuffperson_k1"), ("Jain", "lwequalperson_k1"), ("Max-min", "lwmaxminperson_k1")]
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
        xs = load(lv, nm); r = dict(method=lab, n=len(xs))
        for g, hi in (("H", True), ("L", False)):
            sel = lambda x: x[x.x0 == 1] if hi else x[x.x0 != 1]
            f = lambda c: np.mean([sel(x)[c].mean() for x in xs])
            r["eff_" + g] = np.mean([(sel(x).network_return / base.loc[sel(x).index]).mean() for x in xs])
            r["viol_" + g] = f("violations_total"); r["rlr_" + g] = f("veh_red_runs_total"); r["rlr1000_" + g] = f("veh_red_runs_per_1000")
            r["crash_" + g] = np.mean([0.012 * (sel(x)["veh_red_runs_per_1000"].mean()) ** 2 for x in xs])
            r["redsh_" + g] = 100 * f("red_arrivals") / f("ped_trips"); r["veh_" + g] = f("veh_wait_mean_s"); r["ped_" + g] = f("ped_wait_mean_s")
        rows.append(r)
    D = pd.DataFrame(rows).set_index("method"); print("==", lv); print(D.round(3).to_string())
    P = D.drop(columns="n"); print((100 * P / P.loc["Pure efficiency"]).round(0).to_string())
