import os, numpy as np, pandas as pd
Q = os.path.expanduser("~/sumo-rl/outputs/b40_free/")
M = [("Linear+log 20%", "gptotperson_qp20"), ("Square+log 200%", "lwptotperson_p200"), ("Pure efficiency", "gptotperson_q0"), ("Square waiting", "gutilperson"),
     ("Sen", "gsenperson"), ("Sufficiency", "lwsuffperson_k1"), ("Jain", "lwequalperson_k1"), ("Max-min", "lwmaxminperson_k1")]
def load(lv, nm, s, e):
    f = Q + f"test/{lv}/{nm}_s{s}/drain_ep{e}/episode_rows.csv"
    return pd.read_csv(f).set_index("omega_id") if os.path.exists(f) else None
pd.set_option("display.width", 250)
for lv in ("m0", "m4", "m5", "m6", "m7"):
    ref = [x for x in (load(lv, "gptotperson_q0", s, e) for s in range(24, 32) for e in (2000, 2500, 3000)) if x is not None]
    if not ref: print("no", lv); continue
    base = pd.concat([x.network_return for x in ref], axis=1).mean(axis=1)
    rows = []
    for lab, nm in M:
        xs = [x for x in (load(lv, nm, s, e) for s in range(24, 32) for e in (2000, 2500, 3000)) if x is not None]
        r = dict(method=lab, n=len(xs))
        for g, x0 in (("H", 1), ("L", 0)):
            def f(c): return np.mean([x[x.x0 == 1][c].mean() if x0 == 1 else x[x.x0 != 1][c].mean() for x in xs])
            sel = lambda x: x[x.x0 == 1] if x0 == 1 else x[x.x0 != 1]
            r["eff_" + g] = np.mean([(sel(x).network_return / base.loc[sel(x).index]).mean() for x in xs])
            r["viol_" + g] = f("violations_total"); r["redshare_" + g] = 100 * f("red_arrivals") / f("ped_trips")
            r["rate_" + g] = 100 * f("violations_total") / max(f("red_arrivals"), 1e-9)
            r["ped_" + g] = f("ped_wait_mean_s"); r["veh_" + g] = f("veh_wait_mean_s")
            r["rlr_" + g] = f("veh_red_runs_total") if "veh_red_runs_total" in xs[0] else float("nan")
        rows.append(r)
    print("==", lv); print(pd.DataFrame(rows).round(3).to_string(index=False))
