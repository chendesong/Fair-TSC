# Same checkpoints (seeds 24-27) evaluated under three violation models: old (mixed), tfA (Strasbourg level), tfB (alone 14.3 %).
# Weight per method = the one chosen under the old model on omegas 40-44 (agg_cmp_selected.csv); results on all 10 omegas and on 45-49.
import numpy as np, pandas as pd, os
O = "/home/ucemdc3/sumo-rl/outputs/"
sel = pd.read_csv(O + "agg_cmp_selected.csv").query("split == 'val'").set_index("method").w
NAME = {"MAPPO": "mappo", "Linear wait": "gutilperson", "Squared wait": "gobjsqperson", "Sufficiency": "gsuffperson", "Equal (Jain)": "gequalperson",
        "Threshold 120 s": "gthreshperson", "Bounded sacrifice": "gsacinter", "Proportional": "gpropperson", "Sen welfare": "gsenperson"}
OM = {"all": list(range(40, 50)), "test": list(range(45, 50))}
rows = []
for lv in ("tfA", "tfB"):
    nc = pd.read_csv(O + f"quick540_tf/{lv}/pi_NC_s24/drain_ep3000/episode_rows.csv").set_index("omega_id")
    for sp, om in OM.items(): rows.append(dict(model=lv, method="pi_NC", seed=0, split=sp, eff=1.0, viol=nc.loc[om].violations_total.mean(), ped_wait=nc.loc[om].ped_wait_mean_s.mean()))
    for m, base in NAME.items():
        nm = base if m == "MAPPO" else f"{base}_w{int(sel[m])}"
        for s in (24, 25, 26, 27):
            for sp, om in OM.items():
                l = []
                for e in (2000, 2500, 3000):
                    x = pd.read_csv(O + f"quick540_tf/{lv}/{nm}_s{s}/drain_ep{e}/episode_rows.csv").set_index("omega_id").loc[om]
                    l.append(dict(eff=(x.network_return / nc.loc[om].network_return).mean(), viol=x.violations_total.mean(), ped_wait=x.ped_wait_mean_s.mean()))
                rows.append(dict(model=lv, method=m, seed=s, split=sp, **pd.DataFrame(l).mean().to_dict()))
df = pd.DataFrame(rows); df.to_csv(O + "agg_tf_seeds.csv", index=False)
old = pd.read_csv(O + "agg_cmp_seeds.csv")
pd.set_option("display.width", 250)
for sp in ("all", "test"):
    out = []
    for m in ["pi_NC"] + list(NAME):
        r = dict(method=m)
        if m != "pi_NC":
            o = old[(old.method == m) & (old.w == (0 if m == "MAPPO" else sel[m]))]; o = o if sp == "all" else o[o.split == "test"]
            om = old[old.method == "MAPPO"]; om = om if sp == "all" else om[om.split == "test"]
            a, b = o.groupby("seed")[["eff", "violations_total"]].mean(), om.groupby("seed")[["eff", "violations_total"]].mean()
            r.update(old_eff=a.eff.mean(), old_viol=a.violations_total.mean(), old_dv=(a.violations_total - b.violations_total).mean(), old_better=int((a.violations_total < b.violations_total).sum()))
        for lv in ("tfA", "tfB"):
            d = df[(df.model == lv) & (df.method == m) & (df.split == sp)].set_index("seed"); d0 = df[(df.model == lv) & (df.method == "MAPPO") & (df.split == sp)].set_index("seed")
            r.update({f"{lv}_eff": d.eff.mean(), f"{lv}_viol": d.viol.mean()})
            if m not in ("pi_NC",): r.update({f"{lv}_dv": (d.viol - d0.viol).mean(), f"{lv}_se": (d.viol - d0.viol).std() / 2, f"{lv}_better": int((d.viol < d0.viol).sum()), f"{lv}_pedw": d.ped_wait.mean()})
        out.append(r)
    T = pd.DataFrame(out); T.to_csv(O + f"agg_tf_{sp}.csv", index=False); print("==", sp); print(T.round(3).to_string(index=False))
