import os, re, numpy as np, pandas as pd
Q = os.path.expanduser("~/sumo-rl/outputs/b40_free/")
def load(lv, nm):
    xs = []
    for s in range(24, 32):
        for e in (2000, 2500, 3000):
            f = Q + f"test/{lv}/{nm}_s{s}/drain_ep{e}/episode_rows.csv"
            if os.path.exists(f): xs.append(pd.read_csv(f).set_index("omega_id"))
    return xs
pd.set_option("display.width", 250)
for lv in ("m0", "m8"):
    names = sorted({re.sub(r"_s\d+$", "", d) for d in os.listdir(Q + f"test/{lv}")})
    names = [n for n in names if n == "gptotperson_q0" or n.startswith("gptotperson_qp") or n.startswith("lwptotperson_p")]
    names.sort(key=lambda n: (n.startswith("lw"), int(re.sub(r"\D", "", n.split("_")[1]) or 0)))
    ref = load(lv, "gptotperson_q0"); base = pd.concat([x.network_return for x in ref], axis=1).mean(axis=1)
    rows = []
    for nm in names:
        xs = load(lv, nm); r = dict(method=nm, n=len(xs))
        for g, hi in (("H", True), ("L", False)):
            sel = lambda x: x[x.x0 == 1] if hi else x[x.x0 != 1]
            f = lambda c: np.mean([sel(x)[c].mean() for x in xs]) if c in xs[0] else np.nan
            r["eff_" + g] = np.mean([(sel(x).network_return / base.loc[sel(x).index]).mean() for x in xs])
            r["viol_" + g] = f("violations_total"); r["rlr_" + g] = f("veh_red_runs_total")
            r["veh_" + g] = f("veh_wait_mean_s"); r["ped_" + g] = f("ped_wait_mean_s")
        rows.append(r)
    D = pd.DataFrame(rows).set_index("method"); print("==", lv); print(D.round(2).to_string())
    P = D.drop(columns="n"); print((100 * P / P.loc["gptotperson_q0"]).round(0).to_string())
