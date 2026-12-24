# Violation model 4 (Yang et al. 2015 joint model, 12-23): methods ranked by efficiency and by pedestrian violations,
# validation episodes 40-44 and held-out episodes 45-49, 8 training seeds, checkpoints 2000 / 2500 / 3000.
# Efficiency = sum of person queue / the same under the pi_NC retrained without violations (q540cl), same level and episodes.
# Weight per term = the one chosen before (episodes 40-44 under model 1).  m4 = traffic terciles, m4n = logit without the traffic level.
import numpy as np, pandas as pd
O = "/home/ucemdc3/sumo-rl/outputs/"; SEEDS = tuple(range(24, 32)); BASE = "Linear wait"
M = [("+ Squared wait", "lwobjsqperson"), ("+ Sufficiency", "lwsuffperson"), ("+ Equal (Jain)", "lwequalperson"), ("+ Threshold 120 s", "lwthreshperson"),
     ("+ Bounded sacrifice", "lwsacinter"), ("+ Proportional", "lwpropperson")]
RUNS = [("MAPPO", "mappo", 0), (BASE, "gutilperson_w1", 1), ("Sen welfare", "gsenperson_w1", 1)] + [(l, f"{b}_w{k}", k) for l, b in M for k in (1, 2, 3)]
sel = pd.read_csv(O + "agg_m2_selected.csv"); P = sel[(sel.model == "old") & (sel.split == "val") & (sel.method != "pi_NC")].set_index("method").w.astype(int)
SPL = {"val": list(range(40, 45)), "test": list(range(45, 50))}
rows, ncv = [], {}
for lv in ("m4", "m4n"):
    nc = pd.read_csv(O + f"quick540_m4/{lv}/pi_NC_s24/drain_ep3000/episode_rows.csv").set_index("omega_id")
    for sp, om in SPL.items():
        ncv[lv, sp] = (nc.loc[om].violations_total.mean(), (nc.loc[om].violators_total / nc.loc[om].red_arrivals).mean())
    for label, nm, k in RUNS:
        for s in SEEDS:
            xs = [pd.read_csv(O + f"quick540_m4/{lv}/{nm}_s{s}/drain_ep{e}/episode_rows.csv").set_index("omega_id") for e in (2000, 2500, 3000)]
            for sp, om in SPL.items():
                f = lambda c: np.mean([x.loc[om, c].mean() for x in xs])
                rows.append(dict(model=lv, split=sp, method=label, w=k, seed=s, eff=np.mean([(x.loc[om].network_return / nc.loc[om].network_return).mean() for x in xs]),
                                 viol=f("violations_total"), violators=f("violators_total"), arrivals=f("red_arrivals"),
                                 ped_wait=f("ped_wait_mean_s")))
D = pd.DataFrame(rows); D.to_csv(O + "agg_m4_seeds.csv", index=False)
pd.set_option("display.width", 250); out = []
for lv in ("m4", "m4n"):
    for sp in SPL:
        b = D[(D.model == lv) & (D.split == sp) & (D.method == BASE)].set_index("seed")
        print(f"== {lv} {sp}  pi_NC violations {ncv[lv, sp][0]:.1f}  share crossing on red {ncv[lv, sp][1]:.3f}")
        r = []
        for label in P.index:
            d = D[(D.model == lv) & (D.split == sp) & (D.method == label) & (D.w == P[label])].set_index("seed"); n = len(d); de, dv = d.eff - b.eff, d.viol - b.viol
            r.append(dict(model=lv, split=sp, method=label, w=int(P[label]), n=n, eff=d.eff.mean(), eff_se=d.eff.std() / n ** .5, viol=d.viol.mean(), viol_se=d.viol.std() / n ** .5,
                          d_eff=de.mean(), d_eff_se=de.std() / n ** .5, eff_better=int((de < 0).sum()), d_viol=dv.mean(), d_viol_se=dv.std() / n ** .5, viol_better=int((dv < 0).sum()),
                          share=(d.violators / d.arrivals).mean()))
        r = pd.DataFrame(r); out.append(r)
        print("by efficiency"); print(r.sort_values("eff").drop(columns=["model", "split"]).round(3).to_string(index=False))
        print("by violations"); print(r.sort_values("viol")[["method", "w", "viol", "viol_se", "d_viol", "d_viol_se", "viol_better", "eff", "share"]].round(3).to_string(index=False))
pd.concat(out).to_csv(O + "agg_m4.csv", index=False)
print("== all weights (eff / viol)"); print(D.groupby(["model", "split", "method", "w"], sort=False)[["eff", "viol"]].mean().round(3).unstack(["model", "split"]).to_string())
