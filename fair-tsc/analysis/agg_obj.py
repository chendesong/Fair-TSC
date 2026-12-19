# Object selection: objsq at inter/phase/person, 3 weights, seeds 24-27; MAPPO seeds 24-27. drain eval, late ep 2000/2500/3000.
import numpy as np, pandas as pd, os
O = "/home/ucemdc3/sumo-rl/outputs/"
nc_all = pd.read_csv(O + "nc_ref_fz2n_mixed/eval_drain10/episode_rows.csv").set_index("omega_id")
SPLITS = {"val": list(range(40, 45)), "test": list(range(45, 50))}
COLS = ["violations_total", "veh_wait_mean_s", "ped_wait_mean_s"]
def one(d, om):
    e = pd.read_csv(d + "/episode_rows.csv").set_index("omega_id").loc[om]; nc = nc_all.loc[om]
    r = dict(eff=(e.network_return / nc.network_return).mean())
    for c in COLS: r[c] = e[c].mean()
    return r
G = [("MAPPO", "mappo_w0", 0, "mappo")] + [(f"{sc} w{k}", f"gobjsq{sc}_w{k}", k, sc) for sc in ("inter", "phase", "person") for k in (1, 2, 3)]
rows = []
for sp, om in SPLITS.items():
    r0 = dict(split=sp, method="pi_NC", obj="nc", w=0, seed=0, eff=1.0); nc = nc_all.loc[om]
    for c in COLS: r0[c] = nc[c].mean()
    rows.append(r0)
    for label, name, k, sc in G:
        for s in (24, 25, 26, 27):
            l = [one(d, om) for ep in (2000, 2500, 3000) for d in [O + f"quick540_g2o/val_mixed_{name}_s{s}/drain_ep{ep}"] if os.path.exists(d + "/episode_rows.csv")]
            if len(l) != 3: print("MISSING", label, s, len(l))
            if l: rows.append(dict(split=sp, method=label, obj=sc, w=k, seed=s, **pd.DataFrame(l).mean().to_dict()))
df = pd.DataFrame(rows); df.to_csv(O + "agg_obj_seeds.csv", index=False)
pd.set_option("display.width", 250)
for sp in SPLITS:
    g = df[df.split == sp].groupby("method", sort=False)
    t = g[["eff"] + COLS].mean(); t["eff_sd"] = g.eff.std(); t["viol_sd"] = g.violations_total.std(); t["n"] = g.size()
    print("==", sp); print(t.round(3).to_string())
# paired differences vs MAPPO by seed (test)
for sp in SPLITS:
    d = df[df.split == sp].pivot_table(index="seed", columns="method", values=["eff", "violations_total"])
    print("== paired vs MAPPO,", sp)
    for m in [x[0] for x in G[1:]]:
        de = d["eff"][m] - d["eff"]["MAPPO"]; dv = d["violations_total"][m] - d["violations_total"]["MAPPO"]
        print(f"{m:10s} d_eff {de.mean():+.3f} (se {de.std()/2:.3f})  d_viol {dv.mean():+.1f} (se {dv.std()/2:.1f})  seeds better eff {int((de<0).sum())}/4 viol {int((dv<0).sum())}/4")
