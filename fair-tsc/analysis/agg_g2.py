# Round 3: Fair variants (fz3/fz6-9) vs fz2n C eval-only baselines. val omegas 40-44, late = ep2000/2500/3000, s24/s25.
import numpy as np, pandas as pd, os, glob, sys
O = "/home/ucemdc3/sumo-rl/outputs/"
SUB = sys.argv[1] if len(sys.argv) > 1 else ""          # "" or "drain_" prefix for ep dirs
NCD = O + ("nc_ref_fz2n_mixed/eval" if not SUB else "nc_ref_fz2n_mixed/eval_drain")
nc = pd.read_csv(NCD + "/episode_rows.csv").set_index("omega_id").loc[40:44]
OM = list(nc.index)
def intq(d):
    return np.mean([(-np.load(f"{d}/steps/omega_{int(o):03d}.npz", allow_pickle=True)["raw_rewards"]).mean(0) for o in OM], axis=0)
NCQ = intq(NCD)
def row(d):
    e = pd.read_csv(d + "/episode_rows.csv").set_index("omega_id").loc[40:44]
    r = dict(eff=(e.network_return / nc.network_return).mean(), viol=e.violations_total.mean(), vehQ=e.veh_queue_mean.mean(), pedQ=e.ped_queue_mean.mean())
    for c in ("veh_wait_mean_s", "ped_wait_mean_s", "veh_time_loss_mean_s", "clear_seconds", "cleared", "person_wait_total_s"):
        if c in e: r[c] = e[c].mean()
    f = d + "/intersection_rows.csv"
    if os.path.exists(f):
        ix = pd.read_csv(f)
        if "phase2_green_mean" in ix: r["gPED"] = ix.phase2_green_mean.mean()
    return r, intq(d)
G = [("MAPPO","fz2n","mappo"),("suff PID","fz2n","suff")] + [(f"{i} {sc} w{k}","g2",f"g{i}{sc}_w{k}") for i in ("util","prior","suff","equal","maxmin") for sc in ("inter","phase","person") for k in (1,2,3)]
rows, IQ = [], {}
for label, tag, name in G:
    per_seed, iq = [], []
    for s in (24, 25):
        l = []
        for ep in (2000, 2500, 3000):
            d = O + f"quick540_{tag}/val_mixed_{name}_s{s}/{SUB}ep{ep}"
            if os.path.exists(d + "/episode_rows.csv"):
                r, q = row(d); l.append(r); iq.append(q)
        if l: per_seed.append(pd.DataFrame(l).mean())
    if not per_seed: continue
    ps = pd.DataFrame(per_seed); m = ps.mean().to_dict(); q = np.mean(iq, axis=0); IQ[label] = q
    m["eff_sd"] = abs(ps.eff.iloc[0] - ps.eff.iloc[-1]) / 2
    rat = q / NCQ
    m.update(meanQ=q.mean(), worst=rat.max(), n_gt_nc=int((rat > 1.0).sum()), n_gt_1p1=int((rat > 1.1).sum()), sac=np.clip(rat - 1, 0, None).mean())
    rows.append(dict(method=label, **m))
df = pd.DataFrame(rows).set_index("method")
if "MAPPO" in IQ:
    df["n_gt_mappo"] = [int((IQ[k] > IQ["MAPPO"] * 1.02).sum()) for k in df.index]
pd.set_option("display.width", 320)
print(df[[c for c in ["eff","viol","veh_wait_mean_s","ped_wait_mean_s","worst","eff_sd","cleared"] if c in df]].round(3).to_string()); df.round(4).to_csv(O + f"agg_g2{'_drain' if SUB else ''}.csv")
