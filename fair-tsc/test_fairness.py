"""Unit tests for the Monte-Carlo sacrifice gaps and the temporal credit.

    python test_fairness.py
"""

import numpy as np
import torch

from fairness import (
    PIDFairnessController,
    apply_fair_credit,
    credit_per_step,
    minimax_credit,
    normalize_advantages,
    sacrifice_gaps,
    sacrifice_theil_credit,
    theil_t_index,
)
from rollout_buffer import RolloutBuffer


def test_theil():
    assert abs(theil_t_index(np.ones(16) * 3.0)) < 1e-12
    x = np.zeros(16)
    x[0] = 5.0
    assert theil_t_index(x, eps=1e-6) > 2.0


def test_gaps_and_running_theil():
    rng = np.random.default_rng(0)
    T, N, spc = 360, 16, 9
    nc = -rng.uniform(0, 40, size=(T, N))
    mr = nc - rng.normal(0.5, 3.0, size=(T, N))
    gaps = sacrifice_gaps(nc, mr)
    np.testing.assert_allclose(gaps, np.maximum(nc.sum(0) - mr.sum(0), 0) / T)
    out = sacrifice_theil_credit(nc, mr, spc, eps=1e-6)
    assert np.isclose(out["cost"], theil_t_index(gaps, eps=1e-6))
    # T^(0)=0, sum of r_m equals T_inter, Gamma(t) = T_inter - T^(m(t)-1)
    assert out["running_cost"][0] == 0.0
    assert np.isclose(out["r_m"].sum(), out["cost"])
    g = out["gamma_t"]
    assert g.shape == (T,)
    assert np.isclose(g[0], out["cost"])               # first cycle carries the whole cost
    assert np.isclose(g[-1], out["r_m"][-1])           # last cycle carries only r_M
    assert np.all(g[:spc] == g[0]) and g[spc] != g[0]  # constant within a cycle
    # r_m may be negative (not clipped)
    assert np.isclose(np.cumsum(out["r_m"][::-1])[::-1][3], g[3 * spc])


def test_credit_none_and_minimax():
    rng = np.random.default_rng(1)
    q = rng.uniform(0, 20, size=(180, 16))
    out = minimax_credit(q, 9)
    assert np.isclose(out["cost"], q.mean(0).max())
    c = credit_per_step(out, "none", 180)
    assert np.allclose(c, out["cost"])


def test_advantage_shaping_order():
    """Normalise first, then subtract lambda*Gamma; credit must survive."""
    ids = [f"a{i}" for i in range(4)]
    buf = RolloutBuffer(ids, 4)
    T = 18
    for t in range(T):
        for a in ids:
            buf.add(a, np.zeros(3), np.zeros(12), 0, 0.0, float(np.sin(t)), 0.0, t == T - 1)
    buf.compute_gae({a: 0.0 for a in ids}, 0.99, 0.95, torch.device("cpu"))
    normalize_advantages(buf)
    a0 = buf.flat["advantage"].clone()
    assert abs(float(a0.mean())) < 1e-5 and abs(float(a0.std()) - 1.0) < 1e-4
    gamma = np.linspace(1.0, 0.0, T).astype(np.float32)
    apply_fair_credit(buf, gamma, 2.0)
    diff = (a0 - buf.flat["advantage"]).numpy()
    np.testing.assert_allclose(diff, 2.0 * gamma[buf.flat["step_idx"].numpy()], rtol=1e-6)


def test_pid():
    pid = PIDFairnessController(target=0.05, kp=0.5, ki=0.02, kd=0.1, lambda_max=10, integral_max=20)
    s = pid.update(0.15)
    assert s["C_fair_ema"] == 0.15 and s["lambda_fair"] > 0
    for _ in range(50):
        pid.update(0.0)
    assert pid.lambda_value == 0.0
    assert pid.integral == 0.0                      # never winds below zero
    # a long under-target phase must not delay the response once the cost exceeds the target
    pid = PIDFairnessController(target=1.0, kp=0.5, ki=0.1, kd=0.1, lambda_max=10, integral_max=100, ema_beta=0.0)
    for _ in range(300):
        pid.update(0.5)
    s = pid.update(1.15)
    assert pid.integral > 0 and s["lambda_fair"] > 0
    assert s["pid_derivative"] >= 0
    s = pid.update(1.10)                             # cost falling: derivative term is zero
    assert s["pid_derivative"] == 0.0


if __name__ == "__main__":
    for fn in [test_theil, test_gaps_and_running_theil, test_credit_none_and_minimax,
               test_advantage_shaping_order, test_pid]:
        fn()
        print("ok", fn.__name__)


def test_per_agent_credit():
    """Per-agent charge: only above-mean sacrifice pays, indexed by agent."""
    from fairness import per_agent_theil_credit, credit_per_step, theil_t_index
    gaps = np.array([0.0, 1.0, 3.0, 6.0])
    c = per_agent_theil_credit(gaps)
    assert c[0] == 0.0 and c[1] == 0.0 and c[3] > c[2] > 0.0
    x = gaps + 1e-6
    r = x / x.mean()
    assert np.isclose((r * np.log(r)).mean(), theil_t_index(gaps))
    ids = [f"a{i}" for i in range(4)]
    buf = RolloutBuffer(ids, 4)
    T = 6
    for t in range(T):
        for a in ids:
            buf.add(a, np.zeros(3), np.zeros(12), 0, 0.0, float(np.cos(t)), 0.0, t == T - 1)
    buf.compute_gae({a: 0.0 for a in ids}, 0.99, 0.95, torch.device("cpu"))
    a0 = buf.flat["advantage"].clone()
    credit = credit_per_step({"agent_cost": c}, "per_agent", T)
    apply_fair_credit(buf, credit, 3.0)
    diff = (a0 - buf.flat["advantage"]).numpy()
    np.testing.assert_allclose(diff, 3.0 * c[buf.flat["agent_idx"].numpy()], rtol=1e-6)


def test_intra_credit():
    """Intra cost: phase-wait Theil per intersection; empty phases skipped;
    prefix credit ends at T_intra_i and charges each agent its own term."""
    from fairness import intra_theil_credit, intra_credit_per_step, phase_theil, theil_t_index
    T, N, P, spc = 6, 2, 3, 2
    ws = np.zeros((T, N, P))
    wc = np.zeros((T, N, P))
    # agent 0: equal waits in all phases -> T_intra = 0
    ws[:, 0, :] = 10.0
    wc[:, 0, :] = 1.0
    # agent 1: NS waits 40 s per person, EW 10 s, PED never queued
    ws[:, 1, 0] = 80.0
    wc[:, 1, 0] = 2.0
    ws[:, 1, 1] = 10.0
    wc[:, 1, 1] = 1.0
    out = intra_theil_credit(ws, wc, spc, 1e-6)
    assert np.isclose(out["per_agent"][0], 0.0, atol=1e-9)
    assert np.isclose(out["per_agent"][1], theil_t_index(np.array([40.0, 10.0])))
    assert np.isnan(out["mean_waits"][1, 2])
    assert np.isclose(out["cost"], out["per_agent"].mean())
    g = out["gamma_tn"]
    assert g.shape == (T, N)
    np.testing.assert_allclose(g[:spc, 1], out["per_agent"][1], rtol=1e-6)   # first cycle: T^(0) = 0
    assert phase_theil(np.array([5.0, np.nan, np.nan])) == 0.0
    from fairness import phase_intra
    w = np.array([37.0, 59.0, 36.0])
    r = w / w.mean()
    assert np.isclose(phase_intra(w, 0.0, "upper"), r[1] * np.log(r[1]) / 3)
    assert np.isclose(phase_intra(w, 0.0, "worst"), r.max() - 1)
    assert np.isclose(phase_intra(w, 1e-6, "theil"), theil_t_index(w))
    # one-sided: raising the below-mean phase helps less than under Theil
    w2 = np.array([37.0, 59.0, 40.0])
    for m in ("upper", "worst"):
        o2 = intra_theil_credit(ws, wc, spc, 1e-6, metric=m)
        assert np.isclose(o2["per_agent"][0], 0.0, atol=1e-6)
    gain = {m: 1 - phase_intra(w2, 0.0, m) / phase_intra(w, 0.0, m) for m in ("theil", "upper")}
    assert gain["upper"] < gain["theil"]
    c = intra_credit_per_step(out, "none", T)
    np.testing.assert_allclose(c, np.tile(out["per_agent"], (T, 1)), rtol=1e-6)
    # queue basis: phases compared by summed queue (vehicles x psi_occ), not per person;
    # agent 1: NS 80 x 1.5 = 120, EW 10 x 1.5 = 15, PED 0 (counts, an empty phase is 0, not skipped)
    oq = intra_theil_credit(ws, wc, spc, 1e-6, metric="upper", basis="queue", psi_occ=1.5)
    q1 = np.array([120.0, 15.0, 0.0]) * T + 1e-6
    r1 = q1 / q1.mean()
    assert np.isclose(oq["per_agent"][1], np.where(r1 > 1, r1 * np.log(r1), 0).sum() / 3)
    r0 = np.array([15.0, 15.0, 10.0]) / (40.0 / 3)                    # agent 0: equal counts, vehicles x 1.5
    assert np.isclose(oq["per_agent"][0], 2 * r0[0] * np.log(r0[0]) / 3, rtol=1e-6)
    # many pedestrians with a short per-person wait: wait basis ranks PED lowest, queue basis highest
    wsp = np.zeros((spc, 1, P)); wcp = np.zeros((spc, 1, P))
    wsp[:, 0] = [40.0, 40.0, 100.0]; wcp[:, 0] = [1.0, 1.0, 5.0]
    from fairness import phase_values
    vw = phase_values(wsp.sum(0), wcp.sum(0), "wait")[0]
    vq = phase_values(wsp.sum(0), wcp.sum(0), "queue", 1.5)[0]
    assert vw.argmin() == 2 and vq.argmax() == 2


def test_sufficiency_credit():
    """Sufficientarian cost: waiting above the line; per-intersection temporal credit (12-14)."""
    from fairness import sufficiency_credit
    spc, T = 3, 6
    pw = np.zeros((T, 2)); vw = np.zeros((T, 2))
    pw[:, 0] = [10, 50, 60, 20, 80, 30]          # ped line 40: excess 10, 20, 40 -> 0.25, 0.5, 1.0
    vw[:, 1] = [0, 0, 180, 0, 0, 0]              # veh line 90: excess 90 -> 1.0
    out = sufficiency_credit(pw, vw, spc, 40.0, 90.0)
    assert np.allclose(out["per_agent"], [1.75 / T, 1.0 / T])
    assert np.isclose(out["cost"], (1.75 + 1.0) / T / 2)
    assert np.isclose(out["ped_cost"] + out["veh_cost"], out["cost"])
    g = out["gamma_tn"]
    # cycle 1 carries the whole cost; cycle 2 only what arises from step 3 on
    assert np.allclose(g[:3, 0], 1.75 / T) and np.allclose(g[3:, 0], 1.0 / T)
    assert np.allclose(g[:3, 1], 1.0 / T) and np.allclose(g[3:, 1], 0.0)
    # a line of 0 switches the term off
    assert np.isclose(sufficiency_credit(pw, vw, spc, 40.0, 0.0)["veh_cost"], 0.0)



def test_native_ped_lines():
    """Per-intersection pedestrian line from pi_NC waiting; sufficiency cost with one line per intersection (12-15)."""
    from fairness import native_ped_lines, sufficiency_credit
    nc = np.zeros((10, 3)); nc[:, 0] = 20; nc[:, 1] = 40; nc[:, 2] = 300
    L = native_ped_lines(nc, 40.0, 0.5, 1.5)                 # 40 * n / 120 = 6.7, 13.3, 100 -> clipped
    assert np.allclose(L, [20.0, 20.0, 60.0])
    assert np.allclose(native_ped_lines(np.zeros((4, 2)), 40.0, 0.5, 1.5), 40.0)
    pw = np.full((6, 3), 50.0); vw = np.zeros((6, 3))
    out = sufficiency_credit(pw, vw, 3, L, 90.0)
    assert np.allclose(out["per_agent"], [1.5, 1.5, 0.0])
    assert np.isclose(sufficiency_credit(pw, vw, 3, np.full(3, 40.0), 90.0)["cost"],
                      sufficiency_credit(pw, vw, 3, 40.0, 90.0)["cost"])


def test_scale_grid():
    from fairness import (excess_credit, intra_theil_credit, person_jain_credit, person_worst_excess,
                          phase_intra, phase_sufficiency_excess)
    rng = np.random.default_rng(3)
    T, N, spc = 36, 4, 9
    assert abs(phase_intra(np.array([30.0, 30.0, 30.0]), metric="jain")) < 1e-9
    assert np.isclose(phase_intra(np.array([10.0, 20.0, 60.0]), metric="jain"), 1 - 90.0 ** 2 / (3 * 4100.0), atol=1e-6)
    assert np.isclose(phase_intra(np.array([10.0, np.nan, 60.0]), metric="max"), 60.0, atol=1e-5)
    ws, wc = rng.uniform(0, 50, (T, N, 3)), rng.integers(0, 4, (T, N, 3)).astype(float)
    for metric in ("jain", "max"):
        out = intra_theil_credit(ws, wc, spc, 1e-6, metric, "wait", 1.5)
        assert out["gamma_tn"].shape == (T, N) and np.allclose(out["gamma_tn"][:spc], out["per_agent"][None, :])
    ped, ph = rng.uniform(0, 80, (T, N)), rng.uniform(0, 150, (T, N, 3))
    e = phase_sufficiency_excess(ped, ph, 40.0, 90.0)
    ref = np.maximum(ped - 40, 0) / 40 + np.maximum(ph[:, :, 0] - 90, 0) / 90 + np.maximum(ph[:, :, 1] - 90, 0) / 90
    np.testing.assert_allclose(e, ref)
    wmax = rng.uniform(0, 100, (T, N))
    out = excess_credit(person_worst_excess(wmax), spc)
    assert np.isclose(out["cost"], wmax.max(axis=1).mean())
    n, s1 = rng.integers(1, 9, (T, N)).astype(float), rng.uniform(10, 300, (T, N))
    s2 = s1 ** 2 / n * rng.uniform(1.0, 2.0, (T, N))
    out = person_jain_credit(n, s1, s2, spc)
    assert np.isclose(out["cost"], 1 - s1.sum() ** 2 / (n.sum() * s2.sum())) and out["gamma_t"].shape == (T,)
    assert abs(person_jain_credit(n, 5.0 * n, 25.0 * n, spc)["cost"]) < 1e-12




def test_grid_penalty():
    from fairness import GridPenalty
    rng = np.random.default_rng(5)
    N, dt, psi = 4, 5.0, 1.5
    w = np.array([psi, psi, 1.0])
    steps = []
    for _ in range(6):
        ph = rng.integers(0, 12, (N, 3)).astype(float)
        snap = {"phase_wait_sum": ph * dt, "wait_n": rng.integers(1, 5, N).astype(float), "wait_s1": rng.uniform(10, 200, N),
                "wait_max": rng.uniform(5, 120, N), "ped_over_sum": rng.uniform(0, 2, N), "veh_over_sum": rng.uniform(0, 2, N)}
        snap["wait_s2"] = snap["wait_s1"] ** 2 / snap["wait_n"] * 1.5
        steps.append((-(ph * w).sum(1), snap))
    G = lambda ism, sc: GridPenalty(ism, sc, dt, psi, 20.0, 8.0)
    raw, snap = steps[0]
    q, qp = -raw, snap["phase_wait_sum"] / dt * w
    np.testing.assert_allclose(G("prior", "inter").step(raw, snap), q ** 2)
    np.testing.assert_allclose(G("prior", "phase").step(raw, snap), (qp ** 2).sum(1))
    np.testing.assert_allclose(G("suff", "inter").step(raw, snap), np.maximum(q - 20, 0))
    np.testing.assert_allclose(G("suff", "phase").step(raw, snap), np.maximum(qp - 8, 0).sum(1))
    np.testing.assert_allclose(G("suff", "person").step(raw, snap), snap["ped_over_sum"] + snap["veh_over_sum"])
    np.testing.assert_allclose(G("util", "person").step(raw, snap), snap["wait_s1"])
    np.testing.assert_allclose(G("maxmin", "person").step(raw, snap), snap["wait_max"].max())
    for ism in ("equal", "maxmin"):
        gi, gp = G(ism, "inter"), G(ism, "phase")
        for raw, snap in steps:
            a, b = gi.step(raw, snap), gp.step(raw, snap)
        mq = np.mean([-r for r, _ in steps], axis=0)
        mp = np.mean([s["phase_wait_sum"] / dt * w for _, s in steps], axis=0)
        if ism == "maxmin":
            np.testing.assert_allclose(a, mq.max()); np.testing.assert_allclose(b, mp.max(1))
        else:
            np.testing.assert_allclose(a, 1 - mq.sum() ** 2 / (N * (mq ** 2).sum()))
            np.testing.assert_allclose(b, 1 - mp.sum(1) ** 2 / (3 * (mp ** 2).sum(1)))
        gi.reset(); np.testing.assert_allclose(gi.step(*steps[0]), G(ism, "inter").step(*steps[0]))
    same = np.ones(N) * 3.0
    assert abs(G("equal", "inter").step(-same, steps[0][1])[0]) < 1e-12


def test_grid_objsq():
    """Same squared wait at three objects: person >= phase >= inter (Jensen), equal when everyone waits equally long."""
    from fairness import GridPenalty
    G = lambda sc: GridPenalty("objsq", sc, 5.0, 1.5, 20.0, 8.0)
    raw = np.zeros(2)
    waits = [[[10.0, 30.0], [50.0], [20.0, 20.0, 80.0]], [[40.0, 40.0], [], [40.0]]]      # per intersection, per phase
    snap = {"wait_n": np.array([sum(len(p) for p in x) for x in waits], float),
            "wait_s1": np.array([sum(sum(p) for p in x) for x in waits]),
            "wait_s2": np.array([sum(w * w for p in x for w in p) for x in waits]),
            "ph_wait_n": np.array([[len(p) for p in x] for x in waits], float),
            "ph_wait_s1": np.array([[sum(p) for p in x] for x in waits])}
    pi, pp, pn = G("inter").step(raw, snap), G("phase").step(raw, snap), G("person").step(raw, snap)
    np.testing.assert_allclose(pi[0], 210.0 ** 2 / 6)
    np.testing.assert_allclose(pp[0], 40.0 ** 2 / 2 + 50.0 ** 2 + 120.0 ** 2 / 3)
    np.testing.assert_allclose(pn[0], 100 + 900 + 2500 + 400 + 400 + 6400)
    assert pn[0] > pp[0] > pi[0]
    np.testing.assert_allclose([pi[1], pp[1], pn[1]], 4800.0)


def test_grid_veh():
    """Vehicle-only terms: threshold indicator per intersection, network max, Jain over all waiting vehicles."""
    from fairness import GridPenalty
    G = lambda ism: GridPenalty(ism, "veh", 5.0, 1.5, 20.0, 8.0, 120.0)
    raw = np.zeros(3)
    waits = [[10.0, 130.0], [60.0, 60.0, 60.0], []]
    snap = {"veh_wait_max": np.array([max(w) if w else 0.0 for w in waits]), "veh_wait_n": np.array([len(w) for w in waits], float),
            "veh_wait_s1": np.array([sum(w) for w in waits]), "veh_wait_s2": np.array([sum(x * x for x in w) for w in waits])}
    np.testing.assert_allclose(G("thresh").step(raw, snap), [1.0, 0.0, 0.0])
    np.testing.assert_allclose(G("maxmin").step(raw, snap), [130.0] * 3)
    allw = np.array([10.0, 130.0, 60.0, 60.0, 60.0])
    np.testing.assert_allclose(G("equal").step(raw, snap), [1.0 - allw.sum() ** 2 / (allw.size * (allw ** 2).sum())] * 3)
    same = {"veh_wait_max": np.array([50.0, 50.0, 0.0]), "veh_wait_n": np.array([2.0, 1.0, 0.0]), "veh_wait_s1": np.array([100.0, 50.0, 0.0]), "veh_wait_s2": np.array([5000.0, 2500.0, 0.0])}
    np.testing.assert_allclose(G("equal").step(raw, same), [0.0] * 3, atol=1e-12)
    np.testing.assert_allclose(GridPenalty("thresh", "person", 5.0, 1.5, 20.0, 8.0, 120.0).step(raw, {"wait_max": np.array([119.0, 120.0, 300.0])}), [0.0, 1.0, 1.0])
    for bad in (("thresh", "inter"), ("prior", "veh")):
        try:
            GridPenalty(bad[0], bad[1], 5.0, 1.5, 20.0, 8.0)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def test_grid_prop_sen_sac():
    """Proportional fairness (sum of log waits), Sen welfare (sum x (1 + Gini)), bounded sacrifice against pi_NC."""
    from fairness import GridPenalty, gini
    np.testing.assert_allclose(gini(np.array([5.0, 5.0, 5.0])), 0.0, atol=1e-12)
    np.testing.assert_allclose(gini(np.array([0.0, 0.0, 0.0, 10.0])), 0.75)
    np.testing.assert_allclose(gini(np.array([1.0, 2.0, 3.0])), (abs(1 - 2) + abs(1 - 3) + abs(2 - 3)) * 2 / (2 * 3 * 6.0))
    raw = np.zeros(2)
    snap = {"wait_log": np.array([1.5, 0.0]), "wait_dlog": np.array([0.4, 0.1]), "wait_s1": np.array([100.0, 40.0]), "wait_gini": np.array([0.25, 0.25])}
    np.testing.assert_allclose(GridPenalty("prop", "person", 5.0, 1.5, 20.0, 8.0).step(raw, snap), [1.5, 0.0])
    np.testing.assert_allclose(GridPenalty("ptot", "person", 5.0, 1.5, 20.0, 8.0).step(raw, snap), [0.4, 0.1])
    sen = GridPenalty("sen", "person", 5.0, 1.5, 20.0, 8.0)
    np.testing.assert_allclose(sen.step(raw, snap), [125.0, 50.0])
    assert sen.replace and GridPenalty("util", "person", 5.0, 1.5, 20.0, 8.0).replace and not GridPenalty("prop", "person", 5.0, 1.5, 20.0, 8.0).replace
    g = GridPenalty("sac", "inter", 5.0, 1.5, 20.0, 8.0, 120.0, 0.1)
    ref = np.array([[10.0, 10.0, 0.5], [10.0, 10.0, 0.5]])          # pi_NC person queue [T, N]
    g.set_reference(ref); g.reset()
    np.testing.assert_allclose(g.step(-np.array([10.5, 13.0, 2.0]), {}), [0.0, 0.2, 1.4])       # 5% worse: free; 30%: 0.2; small ref uses 1 person
    np.testing.assert_allclose(g.step(-np.array([10.5, 9.0, 0.0]), {}), [0.0, 0.0, 0.4])        # running means: 10.5, 11, 1
    g.reset()
    np.testing.assert_allclose(g.step(-np.array([8.0, 8.0, 0.0]), {}), [0.0, 0.0, 0.0])         # better off than pi_NC: no charge
    for bad in (("prop", "inter"), ("sen", "phase"), ("sac", "person")):
        try:
            GridPenalty(bad[0], bad[1], 5.0, 1.5, 20.0, 8.0)
            raise AssertionError("expected ValueError")
        except ValueError:
            pass


def test_twofeat_probability():
    """Two-feature violation curve: step between alone and not alone, then a constant rate (Strasbourg defaults)."""
    from violation_model import RiskEventInjector as R
    import config as C
    f = R.twofeat_probability
    np.testing.assert_allclose(f(0, 0.0), C.VIOL_TF_P_ALONE)
    np.testing.assert_allclose(f(1, 0.0), C.VIOL_TF_P_GROUP)
    o = C.VIOL_TF_P_GROUP / (1 - C.VIOL_TF_P_GROUP) * C.VIOL_TF_EXTRA_OR ** 2
    np.testing.assert_allclose(f(3, 0.0), o / (1 + o))
    np.testing.assert_allclose(f(1, 20.0), C.VIOL_TF_P_GROUP + (1 - C.VIOL_TF_P_GROUP) * (1 - np.exp(-C.VIOL_TF_RATE * 20.0)))
    assert f(0, 10.0) > f(1, 10.0) > f(2, 10.0) and f(2, 60.0) > f(2, 10.0)
    # constant rate: the chance to cross in the next 10 s, given not yet, is the same after 10 s and after 50 s
    h = lambda t: (f(1, t + 10.0) - f(1, t)) / (1 - f(1, t))
    np.testing.assert_allclose(h(10.0), h(50.0))


def test_twofeat_follow():
    """Following (12-21): someone crossing on red just before multiplies the arrival odds by VIOL_TF_FOLLOW_OR; off by default."""
    from violation_model import RiskEventInjector as R
    import config as C
    f = R.twofeat_probability
    old = C.VIOL_TF_FOLLOW_OR
    try:
        C.VIOL_TF_FOLLOW_OR = 1.0
        np.testing.assert_allclose(f(0, 0.0, True), f(0, 0.0, False))
        C.VIOL_TF_FOLLOW_OR = 6.27
        for n in (0, 1, 3):
            a, b = f(n, 0.0, False), f(n, 0.0, True)
            np.testing.assert_allclose(b / (1 - b), 6.27 * a / (1 - a))
            assert b > a
    finally:
        C.VIOL_TF_FOLLOW_OR = old
