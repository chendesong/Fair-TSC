"""Check of a control variant (cycle 120 s, no cycle) against the main setting.

    python analysis/b40/check_var.py dump          settings as JSON (to diff between variants)
    python analysis/b40/check_var.py run [seed]    one training scenario, random actions:
        state at the end of the warm-up (time, vehicles, persons, phases), then the control window;
        cyclic: every cycle = NS -> EW -> PED, greens + 3 clearances = cycle length, minimum greens kept
        no cycle: every green run at least its minimum green (5 s decision grid), share of green per phase
"""
import json
import sys

import numpy as np

import config as C


def dump():
    skip = {"RUN_TAG", "SEED", "OUTPUT_ROOT", "CKPT_ROOT"}
    out = {k: v for k, v in vars(C).items()
           if k.isupper() and k not in skip and isinstance(v, (int, float, str, bool, type(None)))}
    print(json.dumps(out, sort_keys=True, indent=0))


def run(seed: int):
    from scenarios import omegas_for
    from sumo_env import FairTSCEnv
    omega = omegas_for("train")[0]
    env = FairTSCEnv(net_file=C.NET_FILE, route_file=omega.route_file)
    env.reset(omega=omega)
    sumo = env.sumo_env.sumo
    tss = [env.traffic_signal(a) for a in env.agent_ids]
    print("mode", C.CONTROL_MODE, "cycle", C.CYCLE_LENGTH, "window", C.NUM_SECONDS, "warm-up", C.WARMUP_SECONDS,
          "actions", env.action_dim, "obs", env.local_obs_dim)
    print("warm-up end: time", float(sumo.simulation.getTime()), "vehicles", sumo.vehicle.getIDCount(),
          "persons", sumo.person.getIDCount(), "phases", [(int(t.green_phase), bool(t.is_yellow)) for t in tss])
    rng = np.random.default_rng(seed)
    hist, done, n = [], False, 0
    while not done:
        _o, _r, _, _, done, _ = env.step({a: int(rng.integers(env.action_dim)) for a in env.agent_ids})
        hist.append([(-1 if t.is_yellow else int(t.green_phase)) for t in tss])
        n += 1
    assert n == C.NUM_SECONDS // C.DELTA_TIME, n
    hist = np.asarray(hist)
    y = C.YELLOW_TIME
    if C.CONTROL_MODE == "cyclic":
        for a in env.agent_ids:
            logs = env.traffic_signal(a).cycle_log
            assert len(logs) == C.NUM_SECONDS // C.CYCLE_LENGTH, (a, len(logs))
            for c in logs:
                g = [c["green_0"], c["green_1"], c["green_2"]]
                assert abs(sum(g) + 3 * y - C.CYCLE_LENGTH) < 1e-6, (a, c)
                assert g[0] >= C.MIN_GREEN and g[1] >= C.MIN_GREEN and g[2] >= C.PED_MIN_GREEN, (a, c)
        print("cycles per intersection", C.NUM_SECONDS // C.CYCLE_LENGTH, "first", env.cycle_logs()[env.agent_ids[0]][0])
    else:
        short = {0: 10 ** 9, 1: 10 ** 9, 2: 10 ** 9}
        for j in range(hist.shape[1]):
            col, i = hist[:, j], 0
            while i < len(col):
                k = i
                while k < len(col) and col[k] == col[i]:
                    k += 1
                if col[i] >= 0 and i > 0 and k < len(col):          # complete green runs only
                    short[int(col[i])] = min(short[int(col[i])], (k - i) * C.DELTA_TIME)
                i = k
        short = {p: v - C.YELLOW_TIME for p, v in short.items()}   # a run sampled every 5 s includes the clearance before it
        print("shortest complete green run (s) NS / EW / PED:", short[0], short[1], short[2])
        assert short[0] >= C.MIN_GREEN and short[1] >= C.MIN_GREEN and short[2] >= C.PED_MIN_GREEN, short
    print("share of decision steps NS / EW / PED / clearance:",
          [round(float((hist == p).mean()), 3) for p in (0, 1, 2, -1)])
    env.close()
    print("OK")


if __name__ == "__main__":
    dump() if sys.argv[1] == "dump" else run(int(sys.argv[2]) if len(sys.argv) > 2 else 0)
