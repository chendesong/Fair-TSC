# Three violation models, held-out episodes 45-49, 8 training seeds (12-22): methods ranked by efficiency and by pedestrian violations.
# Efficiency = sum of person queue / the same under the pi_NC retrained without violations (q540cl).  Policies trained without violation effect.
# Weight per term = the one chosen before (episodes 40-44 under model 1).  m1: stored seed means rescaled to the new pi_NC (same factor for every method).
import numpy as np, pandas as pd
O = "/home/ucemdc3/sumo-rl/outputs/"; SEEDS = tuple(range(24, 32)); OM = list(range(45, 50)); BASE = "Linear wait"
M = [("+ Squared wait", "lwobjsqperson"), ("+ Sufficiency", "lwsuffperson"), ("+ Equal (Jain)", "lwequalperson"), ("+ Threshold 120 s", "lwthreshperson"),
     ("+ Bounded sacrifice", "lwsacinter"), ("+ Proportional", "lwpropperson")]
RUNS = [("MAPPO", "mappo", 0), (BASE, "gutilperson_w1", 1), ("Sen welfare", "gsenperson_w1", 1)] + [(l, f"{b}_w{k}", k) for l, b in M for k in (1, 2, 3)]
sel = pd.read_csv(O + "agg_m2_selected.csv"); P = sel[(sel.model == "old") & (sel.split == "val") & (sel.method != "pi_NC")].set_index("method").w.astype(int)
nc = {lv: pd.read_csv(O + f"quick540_nc2/eval/{lv}/{w}/episode_rows.csv").set_index("omega_id").loc[OM] for lv in ("m1", "m2A", "m3") for w in ("new",)}
nco = pd.read_csv(O + "quick540_nc2/eval/m1/old/episode_rows.csv").set_index("omega_id").loc[OM]
rows = []
for lv, root in (("m2A", "quick540_clean/m2A"), ("m3", "quick540_m3t/m3")):
    for label, nm, k in RUNS:
        for s in SEEDS:
            xs = [pd.read_csv(O + f"{root}/{nm}_s{s}/drain_ep{e}/episode_rows.csv").set_index("omega_id").loc[OM] for e in (2000, 2500, 3000)]
            f = lambda c: np.mean([x[c].mean() for x in xs])
            rows.append(dict(model=lv, method=label, w=k, seed=s, eff=np.mean([(x.network_return / nc[lv].network_return).mean() for x in xs]), viol=f("violations_total"),
                             violators=f("violators_total"), arrivals=f("red_arrivals") if "red_arrivals" in xs[0] else np.nan))
old = pd.read_csv(O + "agg_m2_seeds.csv"); old = old[(old.model == "old") & (old.split == "test")]
fac = (nco.network_return / nc["m1"].network_return).mean()
for _, x in old.iterrows(): rows.append(dict(model="m1", method=x.method, w=int(x.w), seed=int(x.seed), eff=x.eff * fac, viol=x.viol))
D = pd.DataFrame(rows); D.to_csv(O + "agg_rank3_seeds.csv", index=False)
pd.set_option("display.width", 250); out = []
for lv in ("m1", "m2A", "m3"):
    b = D[(D.model == lv) & (D.method == BASE)].set_index("seed")
    print(f"== {lv}  pi_NC violations {nc[lv].violations_total.mean():.1f}")
    r = []
    for label in P.index:
        d = D[(D.model == lv) & (D.method == label) & (D.w == P[label])].set_index("seed"); n = len(d); de, dv = d.eff - b.eff, d.viol - b.viol
        r.append(dict(model=lv, method=label, w=int(P[label]), n=n, eff=d.eff.mean(), eff_se=d.eff.std() / n ** .5, viol=d.viol.mean(), viol_se=d.viol.std() / n ** .5,
                      d_eff=de.mean(), d_eff_se=de.std() / n ** .5, eff_better=int((de < 0).sum()), d_viol=dv.mean(), d_viol_se=dv.std() / n ** .5, viol_better=int((dv < 0).sum()),
                      share=(d.violators / d.arrivals).mean() if lv == "m3" else np.nan))
    r = pd.DataFrame(r); out.append(r)
    print("by efficiency"); print(r.sort_values("eff").round(3).to_string(index=False))
    print("by violations"); print(r.sort_values("viol")[["method", "w", "viol", "viol_se", "d_viol", "d_viol_se", "viol_better", "eff"]].round(3).to_string(index=False))
pd.concat(out).to_csv(O + "agg_rank3.csv", index=False)
print("== model 3, all weights"); print(D[D.model == "m3"].groupby(["method", "w"], sort=False)[["eff", "viol"]].mean().round(3).to_string())
