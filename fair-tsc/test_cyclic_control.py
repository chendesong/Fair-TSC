"""Smoke test of the fixed-cycle hold/advance control on one real omega.

    python test_cyclic_control.py [--seconds 900]

Checks: action space {0,1}; observation = phase one-hot, mu, kappa, ...;
every cycle serves NS -> EW -> PED once with at least the minimum greens;
the three clearances are inside T_cyc; reward = -(psi*veh_q + ped_q).
"""

import argparse
import os

import numpy as np

import config as C
from scenarios import omegas_for
from sumo_env import FairTSCEnv


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seconds", type=int, default=900)
    p.add_argument("--policy", choices=["random", "hold", "advance"], default="random")
    a = p.parse_args()
    omega = omegas_for("train")[0]
    env = FairTSCEnv(net_file=C.NET_FILE, route_file=omega.route_file, num_seconds=a.seconds)
    obs = env.reset(omega=omega)
    assert env.action_dim == 2, env.action_dim
    ts0 = env.traffic_signal(env.agent_ids[0])
    n_lanes = len(ts0.lanes)
    assert env.local_obs_dim == 3 + 1 + 1 + 2 * n_lanes + 8, (env.local_obs_dim, n_lanes)
    rng = np.random.default_rng(0)
    kappas = set()
    done = False
    t = 0
    while not done:
        o = obs[env.agent_ids[0]]
        kappas.add(round(float(o[4]), 4))
        if a.policy == "random":
            act = {ag: int(rng.integers(2)) for ag in env.agent_ids}
        else:
            act = {ag: int(a.policy == "advance") for ag in env.agent_ids}
        obs, _r, _, _, done, _ = env.step(act)
        snap = env.intersection_snapshot()
        raw = np.asarray([env.last_raw_rewards[ag] for ag in env.agent_ids])
        assert np.allclose(raw, -(C.PSI_OCC * snap["veh_queue"] + snap["ped_queue"])), (raw, snap)
        t += 1
    assert t == a.seconds // C.DELTA_TIME, t
    n_cyc = a.seconds // C.CYCLE_LENGTH
    y = C.YELLOW_TIME
    for ag in env.agent_ids:
        logs = env.traffic_signal(ag).cycle_log
        assert len(logs) == n_cyc, (ag, len(logs))
        for c in logs:
            g = [c["green_0"], c["green_1"], c["green_2"]]
            assert abs(sum(g) + 3 * y - C.CYCLE_LENGTH) < 1e-6, (ag, c)
            assert g[0] >= C.MIN_GREEN and g[1] >= C.MIN_GREEN and g[2] >= C.PED_MIN_GREEN, (ag, c)
    ex = env.cycle_logs()[env.agent_ids[0]][:3]
    print("obs dim", env.local_obs_dim, "lanes", n_lanes, "kappa values", sorted(kappas))
    print("first cycles", ex)
    print("counters", env.control_counters()[env.agent_ids[0]])
    env.close()
    print("OK")


if __name__ == "__main__":
    main()
