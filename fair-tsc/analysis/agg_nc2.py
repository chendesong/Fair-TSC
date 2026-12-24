# pi_NC retrained without violations (12-22, tag q540cl) against the 12-12 pi_NC (tag q540w, trained with the violation effect on).
# 1. both reference policies under every violation model (drain, omegas 40-49);  2. calibrated weights old / new;
# 3. efficiency of the trained policies with the new pi_NC as the denominator (the policies themselves are unchanged).
#    m2A / m2B / m3 / m3g: recomputed per episode from the evaluation rows; m1: the stored mean times the mean ratio old / new (approximate).
import numpy as np, pandas as pd, os
O = "/home/ucemdc3/sumo-rl/outputs/"; Q = O + "quick540_nc2/"
SEEDS = tuple(range(24, 32)); SPL = {"val": list(range(40, 45)), "test": list(range(45, 50))}; BASE = "Linear wait"
M = [("+ Squared wait", "lwobjsqperson"), ("+ Sufficiency", "lwsuffperson"), ("+ Equal (Jain)", "lwequalperson"), ("+ Threshold 120 s", "lwthreshperson"),
     ("+ Bounded sacrifice", "lwsacinter"), ("+ Proportional", "lwpropperson")]
RUNS = [("MAPPO", "mappo", 0), (BASE, "gutilperson_w1", 1), ("Sen welfare", "gsenperson_w1", 1)] + [(l, f"{b}_w{k}", k) for l, b in M for k in (1, 2, 3)]
LV = ("m0", "m1", "m2A", "m2B", "m3", "m3g")
nc = {(lv, w): pd.read_csv(Q + f"eval/{lv}/{w}/episode_rows.csv").set_index("omega_id") for lv in LV for w in ("new", "old")}
pd.set_option("display.width", 250)
print("== reference policies (mean over episodes; return = -sum of person queue, closer to 0 is better)")
r = []
for lv in LV:
    for sp, om in SPL.items():
        a, b = nc[(lv, "old")].loc[om], nc[(lv, "new")].loc[om]
        r.append(dict(model=lv, split=sp, R_old=a.network_return.mean(), R_new=b.network_return.mean(), new_over_old=(b.network_return / a.network_return).mean(),
                      viol_old=a.violations_total.mean(), viol_new=b.violations_total.mean(), vehW_old=a.veh_wait_mean_s.mean(), vehW_new=b.veh_wait_mean_s.mean(),
                      pedW_old=a.ped_wait_mean_s.mean(), pedW_new=b.ped_wait_mean_s.mean()))
R = pd.DataFrame(r); R.to_csv(O + "agg_nc2_reference.csv", index=False); print(R.round(3).to_string(index=False))
chk = pd.read_csv(O + "nc_ref_fz2n_mixed/eval_drain10/episode_rows.csv").set_index("omega_id").loc[range(40, 50)]
print("check: old pi_NC under m1, stored reference vs this run, max |diff| of return:", float((chk.network_return - nc[("m1", "old")].loc[range(40, 50)].network_return).abs().max()))
print("== calibrated weights (old pi_NC record without violations / new)")
def env(p): return {l.split("=")[0]: float(l.split("=")[1]) for l in open(p) if "=" in l and not l.startswith("#")}
a, b = env(O + "quick540_clean/coefs_clean.env"), env(Q + "coefs_clean.env")
print(pd.DataFrame([dict(key=k, old=a[k], new=b.get(k, np.nan), ratio=b.get(k, np.nan) / a[k]) for k in a if k.startswith(("MQ", "MP_", "COEF_util", "COEF_sen")) or k.endswith("_1")]).to_string(index=False))
sel = pd.read_csv(O + "agg_m2_selected.csv"); P = sel[(sel.model == "old") & (sel.split == "val") & (sel.method != "pi_NC")].set_index("method").w.astype(int)
rows = []
for lv, root in (("m2A", "quick540_clean/m2A"), ("m2B", "quick540_clean/m2B"), ("m3", "quick540_m3/m3"), ("m3g", "quick540_m3/m3g")):
    for label, nm, k in RUNS:
        if k != P[label]: continue
        for s in SEEDS:
            xs = [pd.read_csv(O + f"{root}/{nm}_s{s}/drain_ep{e}/episode_rows.csv").set_index("omega_id") for e in (2000, 2500, 3000)]
            for sp, om in SPL.items():
                if not set(om) <= set(xs[0].index): continue
                for w in ("old", "new"):
                    d = nc[(lv, w)].loc[om]
                    rows.append(dict(model=lv, split=sp, method=label, seed=s, ref=w, eff=np.mean([(x.loc[om].network_return / d.network_return).mean() for x in xs]),
                                     viol=np.mean([x.loc[om].violations_total.mean() for x in xs])))
D = pd.DataFrame(rows)
old1 = pd.read_csv(O + "agg_m2_seeds.csv"); old1 = old1[old1.model == "old"]
for sp, om in SPL.items():
    f = (nc[("m1", "old")].loc[om].network_return / nc[("m1", "new")].loc[om].network_return).mean()
    for label in P.index:
        d = old1[(old1.method == label) & (old1.w == P[label]) & (old1.split == sp)]
        for _, x in d.iterrows():
            rows.append(dict(model="m1", split=sp, method=label, seed=x.seed, ref="old", eff=x.eff, viol=x.viol)); rows.append(dict(model="m1", split=sp, method=label, seed=x.seed, ref="new", eff=x.eff * f, viol=x.viol))
D = pd.DataFrame(rows); D.to_csv(O + "agg_nc2_seeds.csv", index=False)
T = D.groupby(["split", "model", "method", "ref"], sort=False).agg(eff=("eff", "mean"), viol=("viol", "mean")).reset_index()
W = T.pivot_table(index=["split", "method"], columns=["model", "ref"], values="eff", sort=False).round(3)
ORDER = [BASE] + [m for m, _ in M] + ["Sen welfare", "MAPPO"]
print("== efficiency with the old / the new pi_NC as denominator")
for sp in SPL: print(sp); print(W.loc[sp].reindex(ORDER).to_string())
W.to_csv(O + "agg_nc2_eff.csv")
