"""Fair-TSC environment wrapper.

Thin functional wrapper around ``sumo_rl.parallel_env`` used by every
learning method.  Changes for the revised paper:

* reset(omega=...) loads the omega's route file and sets the SUMO seed to
  its sumo_seed (change list 1.19 step 1);
* cyclic hold/advance control, kappa in the observation and the
  person-based reward are configured on TrafficSignal from config.py;
* phase-start logging / intra-intersection Theil removed (change list 1.6);
  per-cycle phase green durations come from TrafficSignal.cycle_log;
* raw (unscaled) per-intersection rewards and queues are exposed for the
  sacrifice gaps and the evaluation metrics.

The legacy C_p / C_s return slots are kept as zeros.
"""

from __future__ import annotations

import os
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

os.environ.setdefault("LIBSUMO_AS_TRACI", "1")

if "SUMO_HOME" not in os.environ:
    fake = "/tmp/sumo_fake" if os.name != "nt" else os.path.join(os.getenv("TEMP", "."), "sumo_fake")
    os.makedirs(os.path.join(fake, "tools"), exist_ok=True)
    os.environ["SUMO_HOME"] = fake

import sumo_rl
from sumo_rl.environment.observations import PedestrianObservationFunction
from sumo_rl.environment.traffic_signal import TrafficSignal

import config as C
from fairness import gini, gini_weighted


def configure_traffic_signal_class():
    """Wire config.py into the TrafficSignal class attributes."""
    TrafficSignal.psi_occ = C.PSI_OCC
    TrafficSignal.control_mode = C.CONTROL_MODE
    TrafficSignal.cycle_length = C.CYCLE_LENGTH
    TrafficSignal.ped_min_green = C.PED_MIN_GREEN
    TrafficSignal.lambda_w = C.VIOL_ETA_W
    TrafficSignal.k_w = C.VIOL_NU_W
    TrafficSignal.beta_f = C.VIOL_BETA_F


configure_traffic_signal_class()


class FairTSCEnv:
    """Thin functional wrapper around ``sumo_rl.parallel_env``."""

    def __init__(
        self,
        net_file: str,
        route_file: str,
        out_csv_name: Optional[str] = None,
        num_seconds: int = C.NUM_SECONDS,
        delta_time: int = C.DELTA_TIME,
        min_green: int = C.MIN_GREEN,
        yellow_time: int = C.YELLOW_TIME,
        use_gui: bool = False,
        additional_sumo_cmd: Optional[str] = None,
        time_to_teleport: Optional[int] = None,
    ):
        self.net_file = net_file
        self.route_file = route_file
        self.out_csv_name = out_csv_name
        self.num_seconds = num_seconds
        self.delta_time = delta_time
        self.min_green = min_green
        self.yellow_time = yellow_time
        self.use_gui = use_gui
        self.additional_sumo_cmd = additional_sumo_cmd
        self.time_to_teleport = C.TIME_TO_TELEPORT if time_to_teleport is None else int(time_to_teleport)
        self.omega = None
        self.warmup_seconds = int(C.WARMUP_SECONDS)   # run before the control window, not recorded
        self._metrics_base: Dict[str, float] = {}

        self._par_env = None
        self.agent_ids: List[str] = []
        self.num_agents = 0
        self.local_obs_dim = 0
        self.global_obs_dim = 0
        self.action_dim = 0
        self.last_raw_rewards: Dict[str, float] = {}

        self._build_env()
        _ = self.reset()

    def _build_env(self):
        if self._par_env is not None:
            try:
                self._par_env.close()
            except Exception:
                pass
            self._par_env = None

        self._par_env = sumo_rl.parallel_env(
            net_file=self.net_file,
            route_file=self.route_file,
            out_csv_name=self.out_csv_name,
            use_gui=self.use_gui,
            num_seconds=self.num_seconds + self.warmup_seconds,
            delta_time=self.delta_time,
            yellow_time=self.yellow_time,
            min_green=self.min_green,
            reward_fn="queue-ped",
            observation_class=PedestrianObservationFunction,
            additional_sumo_cmd=self.additional_sumo_cmd,
            time_to_teleport=self.time_to_teleport,
            sumo_warnings=False,
            # per-step info dicts are not used by the Fair-TSC loops; they
            # cost many TraCI calls per step
            add_system_info=False,
            add_per_agent_info=False,
        )

    def _walk_to_sumo_env(self):
        obj = self._par_env
        if hasattr(obj, "aec_env"):
            obj = obj.aec_env
        for _ in range(10):
            if hasattr(obj, "traffic_signals"):
                return obj
            if hasattr(obj, "env"):
                obj = obj.env
                continue
            if hasattr(obj, "unwrapped"):
                obj = obj.unwrapped
                continue
            break
        raise RuntimeError("Could not locate SumoEnvironment in PettingZoo wrapper chain")

    @property
    def sumo_env(self):
        return self._walk_to_sumo_env()

    def set_additional_sumo_cmd(self, cmd: Optional[str]):
        """Change extra SUMO args (e.g. tripinfo output) for the next reset."""
        self.additional_sumo_cmd = cmd
        if self._par_env is not None:
            self.sumo_env.additional_sumo_cmd = cmd

    def reset(self, seed: Optional[int] = None, omega=None) -> Dict[str, np.ndarray]:
        """Reset; with ``omega`` the route file and SUMO seed come from it."""
        if self._par_env is None:
            self._build_env()
        if omega is not None:
            self.omega = omega
            self.route_file = omega.route_file
            self.sumo_env._route = omega.route_file
            seed = int(omega.sumo_seed)

        obs_dict, _ = self._par_env.reset(seed=seed)
        self._metrics_base = {}
        if self.warmup_seconds > 0:
            obs_dict = self._warm_up(obs_dict)
        self._phase_seen = {}                       # persons already counted per (agent, phase)
        self._fit = None

        if not self.agent_ids:
            self.agent_ids = sorted(self._par_env.agents)
            self.num_agents = len(self.agent_ids)
            self.local_obs_dim = self._par_env.observation_space(self.agent_ids[0]).shape[0]
            self.global_obs_dim = self.local_obs_dim * self.num_agents
            self.action_dim = self._par_env.action_space(self.agent_ids[0]).n
        self.last_raw_rewards = {a: 0.0 for a in self.agent_ids}
        return {a: obs_dict[a].astype(np.float32) for a in self.agent_ids}

    def _warm_up(self, obs_dict):
        """Fill the network under the fixed-time plan, then clear the counters
        so the episode statistics cover only the control window."""
        split = {0: float(C.WARMUP_GREEN_NS), 1: float(C.WARMUP_GREEN_EW)}
        cyclic = C.CONTROL_MODE == "cyclic"
        if not cyclic:   # no cycle: the same plan by phase selection; PED gets the rest of CYCLE_LENGTH
            split[2] = float(C.CYCLE_LENGTH) - split[0] - split[1] - 3.0 * float(C.YELLOW_TIME)
        sumo_env = self.sumo_env
        agents = sorted(self._par_env.agents)
        while float(sumo_env.sim_step) < self.warmup_seconds - 1e-9:
            act = {}
            for a in agents:
                ts = sumo_env.traffic_signals[a]
                served = float(sumo_env.sim_step) - float(ts.green_start)
                p = int(ts.green_phase)
                adv = int(not ts.is_yellow and p in split and served >= split[p] - 1e-9)
                act[a] = adv if cyclic else (p + adv) % 3
            obs_dict, _r, _te, _tr, _i = self._par_env.step(act)
        for a in agents:
            ts = sumo_env.traffic_signals[a]
            ts.num_forced_advances = 0
            ts.num_ignored_requests = 0
            ts.cycle_log = []
        raw = self._raw_progress_metrics()
        self._metrics_base = {k: raw[k] for k in ("departed_total", "arrived_total", "teleported_total")}
        return obs_dict

    def step(
        self, action_dict: Dict[str, int]
    ) -> Tuple[Dict[str, np.ndarray], Dict[str, float], Dict[str, float], Dict[str, float], bool, dict]:
        obs_dict, reward_dict, term_dict, trunc_dict, info_dict = self._par_env.step(action_dict)

        next_obs = {a: obs_dict[a].astype(np.float32) for a in self.agent_ids if a in obs_dict}
        self.last_raw_rewards = {a: float(reward_dict.get(a, 0.0)) for a in self.agent_ids}
        rewards = {a: r / C.REWARD_SCALE for a, r in self.last_raw_rewards.items()}

        c_p = {a: 0.0 for a in self.agent_ids}
        c_s = {a: 0.0 for a in self.agent_ids}
        done_all = all(term_dict.get(a, False) or trunc_dict.get(a, False) for a in self.agent_ids)
        return next_obs, rewards, c_p, c_s, done_all, info_dict

    def get_global_obs(self, obs_dict: Dict[str, np.ndarray]) -> np.ndarray:
        return np.concatenate([obs_dict[a] for a in self.agent_ids], axis=0).astype(np.float32)

    # ── raw per-intersection measurements ────────────────────────────

    def traffic_signal(self, agent: str):
        return self.sumo_env.traffic_signals[agent]

    def _vehicle_phase_lanes(self, agent: str, ts) -> List[List[str]]:
        """Incoming lanes served by each vehicle phase (NS = 0, EW = 1): a lane
        belongs to a phase if one of its controlled links is green in it."""
        cache = self.__dict__.setdefault("_phase_lane_cache", {})
        if agent not in cache:
            links = ts.sumo.trafficlight.getControlledLinks(ts.id)
            groups: List[List[str]] = []
            for p in range(ts.num_green_phases - 1):          # last green phase = PED
                state = ts.green_phases[p].state
                lanes = []
                for idx, conns in enumerate(links):
                    if idx < len(state) and state[idx] in "Gg":
                        for conn in conns:
                            if conn and conn[0] in ts.lanes and conn[0] not in lanes:
                                lanes.append(conn[0])
                groups.append(lanes)
            cache[agent] = groups
        return cache[agent]

    def phase_wait_snapshot(self) -> Dict[str, np.ndarray]:
        """Per intersection and phase (NS, EW, PED), [N, 3] each:

        phase_wait_sum : queue * Delta t at this epoch (person-seconds of
                         waiting; halted vehicles on the lanes the phase
                         serves, waiting pedestrians on the 4 crosswalks,
                         same counts as the reward)
        phase_wait_cnt : persons seen queuing for that phase for the first
                         time this episode

        Summed over the episode, sum / cnt = total waiting time per person
        of the phase.  Vehicles are counted per vehicle in both: every
        occupant waits as long as the vehicle, so psi_occ cancels.
        """
        n = self.num_agents
        dt = float(self.delta_time)
        wsum = np.zeros((n, 3), dtype=np.float64)
        wcnt = np.zeros((n, 3), dtype=np.float64)
        sumo = self.traffic_signal(self.agent_ids[0]).sumo
        seen = self.__dict__.setdefault("_phase_seen", {})
        ped_by_crossing: Dict[str, List[str]] = {}
        for pid in sumo.person.getIDList():
            edge = sumo.person.getNextEdge(pid)
            if edge.startswith(":") and sumo.person.getWaitingTime(pid) > 0 and sumo.person.getSpeed(pid) < 0.1:
                ped_by_crossing.setdefault(edge, []).append(pid)
        for i, a in enumerate(self.agent_ids):
            ts = self.traffic_signal(a)
            groups = [list(g) for g in self._vehicle_phase_lanes(a, ts)[:2]]
            groups.append(None)
            for p, lanes in enumerate(groups):
                if lanes is None:
                    ids = [pid for c in ts.crossing_ids for pid in ped_by_crossing.get(c, [])]
                else:
                    ids = [v for lane in lanes for v in sumo.lane.getLastStepVehicleIDs(lane)
                           if sumo.vehicle.getSpeed(v) < 0.1]
                wsum[i, p] = dt * len(ids)
                key = (a, p)
                bucket = seen.setdefault(key, set())
                new = [x for x in ids if x not in bucket]
                bucket.update(new)
                wcnt[i, p] = float(len(new))
        return {"phase_wait_sum": wsum, "phase_wait_cnt": wcnt}

    def set_over_lines(self, ped_lines, veh_line: float) -> None:
        """Lines for wait_over_snapshot: pedestrian line per intersection ([N] or one number), vehicle line (<= 0: off).
        None switches the measure off."""
        if ped_lines is None:
            self._over_lines = None
            return
        self._over_lines = (np.asarray(ped_lines, dtype=np.float64), float(veh_line))

    def wait_over_snapshot(self) -> Dict[str, np.ndarray]:
        """Per intersection: sum over waiting pedestrians of [w - line_i]_+ / line_i (ped_over_sum) and
        sum over waiting vehicles of [w - veh_line]_+ / veh_line (veh_over_sum)."""
        pl, vl = self._over_lines
        pl = np.broadcast_to(pl, (self.num_agents,))
        ped_out = np.zeros(self.num_agents, dtype=np.float64)
        veh_out = np.zeros(self.num_agents, dtype=np.float64)
        ped_w: Dict[str, List[float]] = {}
        sumo = None
        for i, a in enumerate(self.agent_ids):
            ts = self.traffic_signal(a)
            if sumo is None:
                sumo = ts.sumo
                for pid in sumo.person.getIDList():
                    edge = sumo.person.getNextEdge(pid)
                    if not edge.startswith(":"):
                        continue
                    w = float(sumo.person.getWaitingTime(pid))
                    if w > 0 and sumo.person.getSpeed(pid) < 0.1:
                        ped_w.setdefault(edge, []).append(w)
            line = float(pl[i])
            ped_out[i] = sum(max(w - line, 0.0) for c in ts.crossing_ids for w in ped_w.get(c, [])) / line
            if vl > 0:
                veh_out[i] = float(C.WAIT_VEH_W) * sum(max(float(sumo.vehicle.getWaitingTime(v)) - vl, 0.0) for v in ts._get_veh_list()) / vl
        return {"ped_over_sum": ped_out, "veh_over_sum": veh_out}

    def fit_snapshot(self) -> np.ndarray:
        """FIT (Chen et al. 2021, Eq. 2-3), per intersection [N]: sum over the incoming lanes and the crosswalks of
        Q / (L + delta), L = running average (window C.FIT_W steps) of the number that passed per step.  Call once per step."""
        st = getattr(self, "_fit", None)
        if st is None:
            st = self._fit = {"ids": {}, "L": {}}
        sumo = self.traffic_signal(self.agent_ids[0]).sumo
        ped_now: Dict[str, set] = {}
        for pid in sumo.person.getIDList():
            edge = sumo.person.getNextEdge(pid)
            if edge.startswith(":") and sumo.person.getWaitingTime(pid) > 0 and sumo.person.getSpeed(pid) < 0.1:
                ped_now.setdefault(edge, set()).add(pid)
        out = np.zeros(self.num_agents, dtype=np.float64)
        a_w = 1.0 / max(float(C.FIT_W), 1.0)
        for i, a in enumerate(self.agent_ids):
            ts = self.traffic_signal(a)
            items = [(l, set(sumo.lane.getLastStepVehicleIDs(l)), float(sumo.lane.getLastStepHaltingNumber(l))) for l in ts.lanes]
            items += [(c, ped_now.get(c, set()), float(len(ped_now.get(c, ())))) for c in ts.crossing_ids]
            for key, now_ids, q in items:
                k = (a, key)
                if k in st["ids"]:
                    passed = float(len(st["ids"][k] - now_ids))
                    st["L"][k] = (1.0 - a_w) * st["L"][k] + a_w * passed if k in st["L"] else passed
                st["ids"][k] = now_ids
                out[i] += q / (st["L"].get(k, 0.0) + float(C.FIT_DELTA))
        return out

    def person_wait_snapshot(self) -> Dict[str, np.ndarray]:
        """Individual waiting times (s) of the waiting vehicles and pedestrians, per intersection [N]:
        wait_n (how many wait), wait_s1 (sum), wait_s2 (sum of squares), wait_max (longest);
        and per phase NS, EW, PED [N, 3]: ph_wait_n, ph_wait_s1, ph_wait_max."""
        n = self.num_agents
        out = {k: np.zeros(n, dtype=np.float64) for k in ("wait_n", "wait_s1", "wait_s2", "wait_max",
                                                           "veh_wait_n", "veh_wait_s1", "veh_wait_s2", "wait_dlog", "wait_gini")}
        everyone: List[np.ndarray] = []
        weights: List[np.ndarray] = []
        out.update({k: np.zeros((n, 3), dtype=np.float64) for k in ("ph_wait_n", "ph_wait_s1", "ph_wait_max")})
        sumo = self.traffic_signal(self.agent_ids[0]).sumo
        ped_w: Dict[str, List[float]] = {}
        for pid in sumo.person.getIDList():
            edge = sumo.person.getNextEdge(pid)
            if not edge.startswith(":"):
                continue
            w = float(sumo.person.getWaitingTime(pid))
            if w > 0 and sumo.person.getSpeed(pid) < 0.1:
                ped_w.setdefault(edge, []).append(w)
        for i, a in enumerate(self.agent_ids):
            ts = self.traffic_signal(a)
            vw = {v: float(sumo.vehicle.getWaitingTime(v)) for v in ts._get_veh_list()}
            pw = [w for c in ts.crossing_ids for w in ped_w.get(c, [])]
            vpos = np.asarray([w for w in vw.values() if w > 0], dtype=np.float64)      # vehicles only
            if vpos.size:
                out["veh_wait_n"][i], out["veh_wait_s1"][i], out["veh_wait_s2"][i] = vpos.size, vpos.sum(), float((vpos ** 2).sum())
            allw = np.asarray([w for w in vw.values() if w > 0] + pw, dtype=np.float64)
            if allw.size:
                wt = np.concatenate([np.full(vpos.size, float(C.WAIT_VEH_W)), np.ones(len(pw))])   # a vehicle counts as WAIT_VEH_W persons
                out["wait_n"][i], out["wait_s1"][i] = wt.sum(), (wt * allw).sum()
                out["wait_s2"][i], out["wait_max"][i] = float((wt * allw ** 2).sum()), allw.max()
                # increment over the last step of log(1 + w / tau): summed over a person's wait it gives log(1 + total wait / tau)
                out["wait_dlog"][i] = float((wt * (np.log1p(allw / C.GRID_TAU) - np.log1p(np.maximum(allw - float(C.DELTA_TIME), 0.0) / C.GRID_TAU))).sum())
                everyone.append(allw); weights.append(wt)
            groups = [list(g) for g in self._vehicle_phase_lanes(a, ts)[:2]]
            for p, lanes in enumerate(groups):
                ws = []
                for lane in lanes:
                    for v in sumo.lane.getLastStepVehicleIDs(lane):
                        w = vw.get(v)
                        if w is None:
                            w = float(sumo.vehicle.getWaitingTime(v))
                        if w > 0:
                            ws.append(w)
                if ws:
                    out["ph_wait_n"][i, p], out["ph_wait_s1"][i, p], out["ph_wait_max"][i, p] = len(ws), sum(ws), max(ws)
            if pw:
                out["ph_wait_n"][i, 2], out["ph_wait_s1"][i, 2], out["ph_wait_max"][i, 2] = len(pw), sum(pw), max(pw)
        if everyone:                                             # Gini of all waiting times in the network, same value for every i
            out["wait_gini"][:] = (gini(np.concatenate(everyone)) if float(C.WAIT_VEH_W) == 1.0
                                   else gini_weighted(np.concatenate(everyone), np.concatenate(weights)))
        if os.environ.get("FAIR_TSC_LOG_PHASE") == "1":          # 12-31: record the green phase per intersection (analysis only, default off)
            out["green_phase"] = np.asarray([float(self.traffic_signal(a).green_phase) for a in self.agent_ids], dtype=np.float64)
        return out

    def wait_sq_snapshot(self, ref: float) -> np.ndarray:
        """Per intersection: sum over waiting vehicles and waiting pedestrians of (waiting time / ref)^2."""
        out = np.zeros(self.num_agents, dtype=np.float64)
        ped_sq: Dict[str, float] = {}
        sumo = None
        for i, a in enumerate(self.agent_ids):
            ts = self.traffic_signal(a)
            if sumo is None:
                sumo = ts.sumo
                for pid in sumo.person.getIDList():
                    edge = sumo.person.getNextEdge(pid)
                    if not edge.startswith(":"):
                        continue
                    w = float(sumo.person.getWaitingTime(pid))
                    if w > 0 and sumo.person.getSpeed(pid) < 0.1:
                        ped_sq[edge] = ped_sq.get(edge, 0.0) + (w / ref) ** 2
            v_sq = 0.0
            for v in ts._get_veh_list():
                v_sq += (float(sumo.vehicle.getWaitingTime(v)) / ref) ** 2
            out[i] = v_sq + sum(ped_sq.get(c, 0.0) for c in ts.crossing_ids)
        return out

    def intersection_snapshot(self, detailed: bool = False) -> Dict[str, np.ndarray]:
        """Per-intersection quantities at the current step, ordered by agent_ids.

        veh_queue : halting vehicles on the controlled incoming lanes
        ped_queue : waiting pedestrians over the 4 crosswalks
        lane_q_sq : abs_queue penalty base, sum over incoming vehicle lanes of
                    (halting vehicles)^2 plus sum over the 4 crosswalks of
                    (waiting pedestrians)^2
        With detailed=True also ped_wait_total, ped_wait_max, veh_wait_max.
        """
        n = self.num_agents
        out = {
            "veh_queue": np.zeros(n, dtype=np.float64),
            "ped_queue": np.zeros(n, dtype=np.float64),
            "lane_q_sq": np.zeros(n, dtype=np.float64),
        }
        if detailed:
            out.update(
                {
                    "ped_wait_total": np.zeros(n, dtype=np.float64),
                    "ped_wait_max": np.zeros(n, dtype=np.float64),
                    "veh_wait_max": np.zeros(n, dtype=np.float64),
                }
            )
        for i, a in enumerate(self.agent_ids):
            ts = self.traffic_signal(a)
            lane_q = [ts.sumo.lane.getLastStepHaltingNumber(l) for l in ts.lanes]
            out["veh_queue"][i] = float(sum(lane_q))
            out["lane_q_sq"][i] = float(sum(q * q for q in lane_q))
            ped = ts.get_pedestrian_data_per_crossing()
            out["ped_queue"][i] = float(sum(d["queue"] for d in ped.values()))
            out["lane_q_sq"][i] += float(sum(d["queue"] ** 2 for d in ped.values()))
            if detailed:
                out["ped_wait_total"][i] = float(sum(d["total_wait"] for d in ped.values()))
                out["ped_wait_max"][i] = float(max(d["max_wait"] for d in ped.values()))
                vw = 0.0
                for v in ts._get_veh_list():
                    vw = max(vw, float(ts.sumo.vehicle.getWaitingTime(v)))
                out["veh_wait_max"][i] = vw
        if detailed:
            out.update(self.phase_wait_snapshot())
            out.update(self.person_wait_snapshot())
            if C.FAIRNESS_TYPE == "grid" and C.GRID_ISM == "fit":
                out["fit_pen"] = self.fit_snapshot()
            if getattr(self, "_over_lines", None) is not None:
                out.update(self.wait_over_snapshot())
        return out

    def cycle_logs(self) -> Dict[str, List[dict]]:
        return {a: list(self.traffic_signal(a).cycle_log) for a in self.agent_ids}

    def control_counters(self) -> Dict[str, Dict[str, int]]:
        return {
            a: {
                "forced_advances": int(self.traffic_signal(a).num_forced_advances),
                "ignored_requests": int(self.traffic_signal(a).num_ignored_requests),
            }
            for a in self.agent_ids
        }

    def get_simulation_progress_metrics(self) -> Dict[str, float]:
        """Departed / arrived / teleported during the control window (warm-up excluded)."""
        out = self._raw_progress_metrics()
        for k, v in self._metrics_base.items():
            out[k] -= v
        return out

    def _raw_progress_metrics(self) -> Dict[str, float]:
        sumo_env = self.sumo_env
        return {
            "departed_total": float(getattr(sumo_env, "num_departed_vehicles", 0.0)),
            "arrived_total": float(getattr(sumo_env, "num_arrived_vehicles", 0.0)),
            "teleported_total": float(getattr(sumo_env, "num_teleported_vehicles", 0.0)),
            "active_vehicles_end": float(len(sumo_env.sumo.vehicle.getIDList())) if sumo_env.sumo else 0.0,
            "pending_vehicles_end": float(len(sumo_env.sumo.simulation.getPendingVehicles())) if sumo_env.sumo else 0.0,
        }

    def close(self):
        if self._par_env is not None:
            try:
                self._par_env.close()
            except Exception:
                pass
            self._par_env = None
