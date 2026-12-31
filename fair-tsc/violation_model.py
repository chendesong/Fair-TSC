"""Pedestrian non-compliance layer (paper Sec. "Stochastic Pedestrian
Non-compliance Model").

Every control interval, for each crosswalk z of intersection i:

    Delta H = [ (w/eta_w)^nu_w - ([w - dt]_+/eta_w)^nu_w ]_+ * exp(-beta_f f)
    p_step  = 1 - exp(-Delta H)
    p_event = 1 - (1 - p_step)^q

and a Bernoulli draw (common random number keyed by the omega seed, the
decision epoch and the crosswalk) decides whether a red-light crossing event
happens.  An event slows the lead vehicles on the lanes that conflict with
the crosswalk.  Violations are never part of the reward.

eta_w / nu_w / beta_f are read from TrafficSignal (lambda_w / k_w / beta_f),
which config.py sets (Yang et al. 2015 by default).

FAIR_TSC_VIOL_MODEL=yang2015_hetero (12-14) uses the model the paper selects
(Table 4, with heterogeneity) at the level of the single pedestrian: person j
has a gamma frailty a_j (mean 1, variance theta; fixed by omega seed and person
id) and, with w_j its own waiting time,

    Delta H_j = a_j [ (w_j/eta_w)^nu_w - ([w_j - dt]_+/eta_w)^nu_w ] exp(-beta_f f)
    p_j       = 1 - exp(-Delta H_j)

A person violates at most once per wait.  A crosswalk has one event in a step if
at least one of its waiting persons violates (the event records how many).

f_{i,z}(t) is the measured conflicting vehicle flow of crosswalk z over the
control interval that just ended, in veh/min: the number of vehicles that
left an incoming lane into a movement whose path conflicts with z, times
60 / Delta t.  Counted every simulation second (step_second).

Moved here unchanged from risk_aware_sim.py so the training/evaluation
pipeline does not import the legacy V_UE evaluator; risk_aware_sim.py
re-exports these names.
"""

from __future__ import annotations

import hashlib
import math
import random
from collections import Counter, deque
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import config as C


@dataclass
class RiskConfig:
    """Violation layer parameters (paper Table params, "Vehicle dynamics").

    IDM-type yielding (paper Eq. car_following_yield / desired_gap):
        G*  = G0 + v tau + v dv / (2 sqrt(a b)),  dv = v (virtual leader stopped)
        d   = min(b_max, a [(G*/G)^2 - 1]_+),     applied every second
    for the first approaching vehicle on each conflict lane, during
    yield_duration_s after the event.  G = distance to the stop line.
    """

    hazard_multiplier: float = 1.0
    conflict_distance_m: float = 6.0     # crossing-path geometry tolerance for conflict lanes
    # IDM parameters (paper Table params)
    a_cf: float = 2.6
    b_comf: float = 4.5
    tau_cf: float = 1.0
    g0: float = 2.5
    b_max: float = 3.0
    yield_duration_s: float = 5.0


class RiskEventInjector:
    """Inject wait-time-driven pedestrian disruption events into SUMO."""

    def __init__(
        self,
        env,
        cfg: RiskConfig,
        seed: int,
        event_plan: Optional[set[Tuple[int, str]]] = None,
        horizon_seconds: float = C.NUM_SECONDS,
    ):
        self.env = env
        self.cfg = cfg
        self.seed = int(seed)
        self.event_plan = event_plan
        self.horizon_seconds = float(horizon_seconds)
        self.events: List[Dict] = []
        self._conflict_lane_cache: Dict[Tuple[str, str], List[str]] = {}
        self.num_events = 0
        self.num_vehicle_slowdowns = 0
        self.num_conflicts = 0                # events that act on at least one vehicle lane
        self.num_violators = 0                # persons (yang2015_hetero); = events otherwise
        self._frailty: Dict[str, float] = {}
        self._violated_at: Dict[str, float] = {}   # person id -> waiting time when it violated
        # zhu2021 state
        self._zhu_sig: Dict[str, dict] = {}
        self._zhu_vol: Dict[Tuple[str, str], deque] = {}
        self._zhu_attr: Dict[str, Tuple[float, float]] = {}
        self._zhu_seen: Dict[str, tuple] = {}   # person -> (wait, p, crosses, crosswalk, time)
        self._zhu_last_viol: Dict[Tuple[str, str], int] = {}
        self._zhu_count: Dict[str, int] = {}
        self._zhu_arrivals = 0
        self._zhu_p_sum = 0.0
        self.active: List[Dict] = []          # active yielding constraints
        self.max_yield_decel = 0.0
        # measured conflicting flow: (ts, crossing) -> vehicles this interval
        self._move_cache: Dict[Tuple[str, str], set] = {}
        self._in_lanes: Dict[str, List[str]] = {}
        self._prev_on_lane: Dict[str, set] = {}
        self._flow_count: Dict[Tuple[str, str], int] = {}
        self.flow_log: List[Tuple[float, str, str, float]] = []
        sumo_env = env._walk_to_sumo_env()
        for ts in sumo_env.traffic_signals.values():
            self._init_flow_tracking(ts)
        sumo_env.step_callbacks.append(self.step_second)

    def apply(self) -> None:
        """Sample pedestrian events and slow nearby vehicles if triggered."""
        sumo_env = self.env._walk_to_sumo_env()
        now = float(getattr(sumo_env, "sim_step", 0.0))

        for agent_id, ts in sumo_env.traffic_signals.items():
            try:
                crossing_data = ts.get_pedestrian_data_per_crossing()
            except Exception:
                continue

            redlen = C.VIOL_MODEL in ("redlen", "mixed", "twofeat")
            zhu = C.VIOL_MODEL == "zhu2021"
            yang4 = C.VIOL_MODEL == "yang2015_joint"
            liu = C.VIOL_MODEL == "liu2022"
            koh = C.VIOL_MODEL == "kohwong2014"
            ys = C.VIOL_MODEL == "yangsun2013"
            hetero = C.VIOL_MODEL == "yang2015_hetero" or redlen or zhu or yang4 or liu or koh or ys
            waiting = self._waiting_persons(ts) if hetero else {}
            red_age = self._red_age(ts, now, waiting) if redlen else 0.0
            for crossing_id, data in crossing_data.items():
                flow = self._take_flow(ts, crossing_id, now)
                if zhu or yang4:
                    self._zhu_push_volume(ts, crossing_id, flow)
                queue = int(data.get("queue", 0) or 0)
                max_wait = float(data.get("max_wait", 0.0) or 0.0)
                if queue <= 0 or max_wait <= 0.0:
                    continue

                step_key = self._step_key(now)
                n_viol = 1
                if zhu:
                    n_viol, p_step, p_event = self._zhu_violators(ts, crossing_id, waiting.get(crossing_id, []), now)
                    u_event = float("nan")
                    triggered = n_viol > 0
                elif yang4:
                    n_viol, p_step, p_event = self._yang_violators(ts, crossing_id, waiting.get(crossing_id, []), now)
                    u_event = float("nan")
                    triggered = n_viol > 0
                elif liu:
                    n_viol, p_step, p_event = self._liu_violators(ts, waiting.get(crossing_id, []), now)
                    u_event = float("nan")
                    triggered = n_viol > 0
                elif ys:
                    n_viol, p_step, p_event = self._ys_violators(ts, waiting.get(crossing_id, []), now)
                    u_event = float("nan")
                    triggered = n_viol > 0
                elif koh:
                    n_viol, p_step, p_event = self._koh_violators(ts, crossing_id, waiting.get(crossing_id, []), flow, now)
                    u_event = float("nan")
                    triggered = n_viol > 0
                elif redlen:
                    n_viol, p_step, p_event = self._redlen_violators(ts, crossing_id, waiting.get(crossing_id, []), red_age)
                    u_event = float("nan")
                    triggered = n_viol > 0
                elif hetero:
                    n_viol, p_step, p_event = self._hetero_violators(ts, waiting.get(crossing_id, []), flow, step_key)
                    u_event = float("nan")
                    triggered = n_viol > 0
                else:
                    p_step = self._per_person_step_probability(ts, max_wait, flow)
                    p_event = 1.0 - (1.0 - p_step) ** queue
                    p_event = min(max(p_event, 0.0), 1.0)
                    u_event = self._common_uniform(step_key, crossing_id)
                    if self.event_plan is None:
                        triggered = u_event < p_event
                    else:
                        triggered = (step_key, crossing_id) in self.event_plan
                if not triggered:
                    continue
                self.num_violators += n_viol

                lanes = self._effective_conflict_lanes(ts, crossing_id, step_key)
                if lanes:
                    self.num_conflicts += 1
                event = {
                    "time": now,
                    "agent_id": agent_id,
                    "crossing_id": crossing_id,
                    "queue": queue,
                    "max_wait": max_wait,
                    "flow_veh_min": flow,
                    "p_step": p_step,
                    "p_event": p_event,
                    "u_event": u_event,
                    "violators": n_viol,
                    "conflict_lanes": " ".join(lanes),
                    "vehicles_slowed": 0,
                    "vehicle_ids": "",
                    "max_decel": 0.0,
                    "_veh": set(),
                }
                self.num_events += 1
                self.events.append(event)
                for lane in lanes:
                    self.active.append(
                        {"ts": ts, "lane": lane, "until": now + float(self.cfg.yield_duration_s), "event": event}
                    )
        # the constraint acts from the event time on
        self._apply_constraints(now)

    # ── yang2015_hetero: single pedestrians with gamma frailty ──

    def _waiting_persons(self, ts) -> Dict[str, List[Tuple[str, float]]]:
        """crossing id -> [(person id, waiting time)] of the queued pedestrians (same filter as
        TrafficSignal.get_pedestrian_data_per_crossing); one scan per decision step, shared by all signals."""
        sumo = ts.sumo
        now = sumo.simulation.getTime()
        cache = getattr(self, "_person_cache", None)
        if cache is None or cache[0] != now:
            by_edge: Dict[str, List[Tuple[str, float]]] = {}
            alive = set()
            for pid in sumo.person.getIDList():
                alive.add(pid)
                next_edge = sumo.person.getNextEdge(pid)
                if not next_edge.startswith(":"):
                    continue
                wait = float(sumo.person.getWaitingTime(pid))
                if wait <= 0 or sumo.person.getSpeed(pid) >= 0.1:
                    continue
                by_edge.setdefault(next_edge, []).append((pid, wait))
            for pid in [p for p in self._violated_at if p not in alive]:
                del self._violated_at[pid]
            cache = (now, by_edge)
            self._person_cache = cache
        return cache[1]

    def _person_frailty(self, pid: str) -> float:
        """Gamma frailty with mean 1 and variance theta, fixed by omega seed and person id."""
        a = self._frailty.get(pid)
        if a is None:
            theta = max(float(C.VIOL_THETA), 1e-9)
            key = f"{self.seed}|frailty|{pid}".encode("utf-8")
            rs = int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), byteorder="big", signed=False)
            a = float(random.Random(rs).gammavariate(1.0 / theta, theta))
            self._frailty[pid] = a
        return a

    def _hetero_violators(self, ts, persons: Sequence[Tuple[str, float]], flow: float, step_key: int):
        """Number of persons of one crosswalk that violate in this step, the largest single-person
        probability and the probability that at least one violates."""
        dt = self._dt(ts)
        n_viol, p_max, p_none = 0, 0.0, 1.0
        for pid, wait in persons:
            done_at = self._violated_at.get(pid)
            if done_at is not None:
                if wait >= done_at:              # still the same wait: already counted
                    continue
                del self._violated_at[pid]       # a new wait started
            base = self._integrated_hazard(ts, wait, flow) - self._integrated_hazard(ts, max(wait - dt, 0.0), flow)
            delta_h = self._person_frailty(pid) * max(base, 0.0) * max(float(self.cfg.hazard_multiplier), 0.0)
            p = 1.0 - math.exp(-delta_h)
            p_max = max(p_max, p)
            p_none *= 1.0 - p
            if self._common_uniform(step_key, f"person|{pid}") < p:
                n_viol += 1
                self._violated_at[pid] = wait
        return n_viol, p_max, 1.0 - p_none

    # ── redlen / mixed: red length (Brosseau 2013), immediate crossers (Li 2013), gaps (Koh & Wong 2014) ──

    def _red_age(self, ts, now: float, waiting) -> float:
        """Time the crosswalks of this signal have been red (never below the longest current wait)."""
        last = getattr(self, "_ped_green_last", None)
        if last is None:
            last = self._ped_green_last = {}
        if not ts.is_yellow and ts.green_phase == ts.ped_phase_index:
            last[ts.id] = now
        age = now - last.setdefault(ts.id, now)
        for c_id in ts.crossing_ids:
            for _pid, wait in waiting.get(c_id, []):
                age = max(age, wait)
        return float(age)

    @staticmethod
    def _red_probability(red_age: float, group: int = 1) -> float:
        z = float(C.VIOL_RED_B0) + float(C.VIOL_RED_B1) * max(float(red_age), 0.0)
        z += float(C.VIOL_GROUP_B) * (max(int(group), 1) - 1)
        return 1.0 / (1.0 + math.exp(-z))

    @staticmethod
    def twofeat_probability(n_before: int, wait: float, follow: bool = False) -> float:
        """P(a person who found n_before pedestrians waiting has crossed on red by waiting time wait).
        follow: someone crossed this crosswalk on red just before the person arrived (odds x VIOL_TF_FOLLOW_OR)."""
        if n_before <= 0:
            p = float(C.VIOL_TF_P_ALONE)
        else:
            g = float(C.VIOL_TF_P_GROUP)
            odds = g / max(1.0 - g, 1e-9) * float(C.VIOL_TF_EXTRA_OR) ** (int(n_before) - 1)
            p = odds / (1.0 + odds)
        if follow and float(C.VIOL_TF_FOLLOW_OR) != 1.0:
            odds = p / max(1.0 - p, 1e-9) * float(C.VIOL_TF_FOLLOW_OR)
            p = odds / (1.0 + odds)
        return p + (1.0 - p) * (1.0 - math.exp(-float(C.VIOL_TF_RATE) * max(float(wait), 0.0)))

    def _redlen_violators(self, ts, crossing_id: str, persons: Sequence[Tuple[str, float]], red_age: float):
        """Persons of one crosswalk that violate in this step; (count, largest intent probability, nan)."""
        dt = self._dt(ts)
        twofeat = C.VIOL_MODEL == "twofeat"
        mixed = C.VIOL_MODEL == "mixed" or twofeat               # both use the gap rule
        group = len(persons)                     # pedestrians waiting at this crosswalk now
        if twofeat:
            seen = getattr(self, "_tf_group", None)
            if seen is None:
                seen = self._tf_group = {}
                self._tf_last = {}               # crosswalk -> step of its last red-light crossing
            step_now = int(round(float(getattr(self.env._walk_to_sumo_env(), "sim_step", 0.0)) / max(dt, 1e-9)))
            last = self._tf_last.get(crossing_id)
            follow = last is not None and 0 < step_now - last <= 1           # someone crossed on red in the previous step
            q_follow = 1.0 - (1.0 - float(C.VIOL_TF_FOLLOW_RATE)) ** float(C.VIOL_TF_FOLLOW_WINDOW) if follow else 0.0
        p_now = self._red_probability(red_age, group)
        gap_ok = None
        n_viol, p_max = 0, 0.0
        for pid, wait in persons:
            done_at = self._violated_at.get(pid)
            if done_at is not None:
                if wait >= done_at:              # still the same wait: already counted
                    continue
                del self._violated_at[pid]       # a new wait started
            arrival = int(round((red_age - wait) / max(dt, 1e-9)))          # stable during one wait
            if twofeat:
                key = seen.get(pid)
                if key is None or key[0] != arrival:             # first step of this wait: who was already waiting here
                    key = seen[pid] = (arrival, sum(1 for _q, w in persons if w > wait), follow, step_now)
                intent = self.twofeat_probability(key[1], wait, key[2])
            elif mixed and self._common_uniform(0, f"type|{pid}") < float(C.VIOL_IMMEDIATE_SHARE):
                intent = 1.0
            else:
                p_arr = self._red_probability(max(red_age - wait, 0.0), group)
                intent = max(1.0 - (1.0 - p_now) / max(1.0 - p_arr, 1e-9), 0.0)
            p_max = max(p_max, intent)
            if self._common_uniform(arrival, f"redlen|{pid}") >= intent:
                # a waiting person may follow someone who has just crossed on red (not in the step it arrived)
                if not (twofeat and q_follow > 0.0 and key[3] < step_now and self._common_uniform(step_now, f"follow|{pid}") < q_follow):
                    continue
            if mixed:
                if gap_ok is None:
                    lanes = self._conflict_lanes_for_crossing(ts, crossing_id)
                    gap_ok = all(self._lead_time_to_stop_line(ts, lane) >= float(C.VIOL_GAP_S) for lane in lanes)
                if not gap_ok:
                    continue                     # goes at the first acceptable gap
            n_viol += 1
            self._violated_at[pid] = wait
        if twofeat and n_viol > 0:
            self._tf_last[crossing_id] = step_now
        return n_viol, p_max, float("nan")

    # ── zhu2021 (violation model 3): Zhu, Sze & Bai 2021, Table 3 Model 1 ──

    def _zhu_signal_init(self, ts) -> dict:
        """Pedestrian red of one signal: when it started and how long the previous one lasted."""
        y = float(ts.yellow_time)
        now = float(self.env._walk_to_sumo_env().sim_step)
        green = (not ts.is_yellow) and ts.green_phase == ts.ped_phase_index
        start = float(getattr(ts, "cycle_start", now)) - y        # the red starts with the clearance that closes the cycle
        if not 0.0 <= now - start <= float(ts.cycle_length):
            start = now
        return {"green": green, "red_start": start, "red_id": 0,
                "prev_red": float(C.WARMUP_GREEN_NS) + float(C.WARMUP_GREEN_EW) + 3.0 * y}   # red of the warm-up plan

    def _zhu_track_signal(self, ts, now: float) -> None:
        """Every simulation second: follow the pedestrian green of the signal."""
        st = self._zhu_sig.get(ts.id)
        if st is None:
            st = self._zhu_sig[ts.id] = self._zhu_signal_init(ts)
            return
        green = (not ts.is_yellow) and ts.green_phase == ts.ped_phase_index
        if green and not st["green"]:
            st["prev_red"] = now - st["red_start"]
        elif st["green"] and not green:
            st["red_start"] = now
            st["red_id"] += 1
        st["green"] = green

    def _zhu_push_volume(self, ts, crossing_id: str, flow: float) -> None:
        """Vehicles over the crosswalk in the last cycle (the control intervals of one cycle)."""
        key = (str(ts.id), crossing_id)
        q = self._zhu_vol.get(key)
        if q is None:
            q = self._zhu_vol[key] = deque(maxlen=max(int(round(float(ts.cycle_length) / self._dt(ts))), 1))
        q.append(float(flow) * self._dt(ts) / 60.0)

    def _zhu_person(self, pid: str) -> Tuple[float, float]:
        """Person part of the logit (gender, age, companion) and the person's coefficient of the number waiting."""
        v = self._zhu_attr.get(pid)
        if v is None:
            z = C.VIOL_ZHU
            key = f"{self.seed}|zhu|{pid}".encode("utf-8")
            rng = random.Random(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), byteorder="big", signed=False))
            x = 0.0
            female, age, comp = rng.random(), rng.random(), rng.random()
            b_f, b_n = rng.gauss(*z["female"]), rng.gauss(*z["n_wait"])
            if female < z["share_female"]:
                x += b_f
            if age < z["share_adolescent"]:
                x += z["adolescent"]
            elif age < z["share_adolescent"] + z["share_elderly"]:
                x += z["elderly"]
            if comp < z["share_companion"]:
                x += z["companion"]
            v = self._zhu_attr[pid] = (x, b_n)
        return v

    @staticmethod
    def zhu_logit(person: float, b_n: float, n_wait: int, others: bool, ttg: float, red: float, lanes: int, volume: float) -> float:
        z = C.VIOL_ZHU
        return (z["const"] + person + b_n * n_wait + (z["others"] if others else 0.0) + z["ttg"] * ttg + z["red"] * red
                + z["lanes"] * lanes + z["volume"] * volume + z["heavy"] * float(C.VIOL_ZHU_HEAVY_PCT))

    @staticmethod
    def zhu_crossing_lanes(net_file: str) -> Dict[str, int]:
        """crossing id -> traffic lanes it crosses (lanes of its crossingEdges that are not pedestrian-only)."""
        import xml.etree.ElementTree as ET
        lanes: Dict[str, int] = {}
        crossings: Dict[str, List[str]] = {}
        for e in ET.parse(net_file).getroot().iter("edge"):
            if e.get("function") == "crossing":
                crossings[e.get("id")] = (e.get("crossingEdges") or "").split()
            elif not e.get("function"):
                lanes[e.get("id")] = sum(1 for ln in e.iter("lane") if ln.get("allow") != "pedestrian")
        return {c: sum(lanes.get(x, 0) for x in edges) for c, edges in crossings.items()}

    def _zhu_lanes(self, crossing_id: str) -> int:
        table = getattr(RiskEventInjector, "_zhu_lane_table", None)
        if table is None or table[0] != C.NET_FILE:
            table = RiskEventInjector._zhu_lane_table = (C.NET_FILE, self.zhu_crossing_lanes(C.NET_FILE))
        n = table[1].get(crossing_id, 0)
        if n <= 0:
            raise RuntimeError(f"zhu2021: no traffic lanes found for crossing {crossing_id}")
        return n

    def _zhu_violators(self, ts, crossing_id: str, persons: Sequence[Tuple[str, float]], now: float):
        """Persons of one crosswalk that cross on red in this step; (count, largest probability, nan)."""
        st = self._zhu_sig.get(ts.id)
        if st is None:
            st = self._zhu_sig[ts.id] = self._zhu_signal_init(ts)
        if st["green"]:
            return 0, 0.0, float("nan")
        elapsed = max(now - st["red_start"], 0.0)
        red = max(st["prev_red"], elapsed)                       # expected red time of this cycle
        key = (str(ts.id), crossing_id)
        vol = self._zhu_vol.get(key)
        volume = sum(vol) * vol.maxlen / len(vol) if vol else 0.0
        lanes = self._zhu_lanes(crossing_id)
        others = self._zhu_last_viol.get(key) == st["red_id"]    # someone crossed here on red during this red
        gone = set()
        for pid, wait in persons:
            d = self._violated_at.get(pid)
            if d is not None and wait >= d:
                gone.add(pid)
        gap_ok = None
        n_viol, p_max = 0, 0.0
        for pid, wait in persons:
            done_at = self._violated_at.get(pid)
            if done_at is not None:
                if wait >= done_at:              # still the same wait: already counted
                    continue
                del self._violated_at[pid]       # a new wait started
            seen = self._zhu_seen.get(pid)
            if seen is None or seen[3] != crossing_id or wait < seen[0] or now - seen[4] > self._dt(ts) + 1e-6:
                # first step of this wait: the decision on arrival
                n_wait = sum(1 for q, w in persons if w > wait and q not in gone)
                ttg = max(red - max(elapsed - wait, 0.0), 0.0)   # expected time to green when the person arrived
                person, b_n = self._zhu_person(pid)
                p = 1.0 / (1.0 + math.exp(-self.zhu_logit(person, b_n, n_wait, others, ttg, red, lanes, volume)))
                k = self._zhu_count[pid] = self._zhu_count.get(pid, 0) + 1     # one random number per arrival
                self._zhu_arrivals += 1
                self._zhu_p_sum += p
                seen = (wait, p, self._common_uniform(k, f"zhu|{pid}") < p)
            self._zhu_seen[pid] = (wait, seen[1], seen[2], crossing_id, now)
            p_max = max(p_max, seen[1])
            if not seen[2]:
                continue
            if C.VIOL_ZHU_GAP:
                if gap_ok is None:
                    cl = self._conflict_lanes_for_crossing(ts, crossing_id)
                    gap_ok = all(self._lead_time_to_stop_line(ts, lane) >= float(C.VIOL_GAP_S) for lane in cl)
                if not gap_ok:
                    continue                     # goes at the first acceptable gap
            n_viol += 1
            self._violated_at[pid] = wait
        if n_viol > 0:
            self._zhu_last_viol[key] = st["red_id"]
        return n_viol, p_max, float("nan")

    # ── yang2015_joint (violation model 4): Yang et al. 2015, logit on arrival (Table 2) + Weibull with frailty (Table 4) ──

    def _yang_person(self, pid: str) -> Tuple[float, float]:
        """Person part (gender, age) of the arrival logit and of the waiting hazard."""
        st = self.__dict__.setdefault("_yang_attr", {})
        v = st.get(pid)
        if v is None:
            y = C.VIOL_YANG
            key = f"{self.seed}|yang|{pid}".encode("utf-8")
            rng = random.Random(int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), byteorder="big", signed=False))
            male, age = rng.random(), rng.random()
            xl = xw = 0.0
            if male < y["share_male"]:
                xl += y["l_male"]; xw += y["w_male"]
            if age < y["share_young"]:
                xl += y["l_young"]; xw += y["w_young"]
            elif age < y["share_young"] + y["share_old"]:
                xl += y["l_old"]; xw += y["w_old"]
            v = st[pid] = (xl, xw)
        return v

    @staticmethod
    def yang_arrival_logit(person: float, n_wait: int, n_cross: int, flow_lane: float) -> float:
        y = C.VIOL_YANG
        lo, hi = float(C.VIOL_YANG_VOL_LOW), float(C.VIOL_YANG_VOL_HIGH)
        if not (lo == lo and hi == hi):
            raise RuntimeError("yang2015_joint needs FAIR_TSC_VIOL_YANG_VOL_LOW and FAIR_TSC_VIOL_YANG_VOL_HIGH")
        vol = y["l_vol_high"] if flow_lane > hi else (y["l_vol_medium"] if flow_lane > lo else 0.0)
        return y["l_const"] + person + y["l_n_wait"] * n_wait + y["l_n_cross"] * n_cross + vol

    @staticmethod
    def yang_wait_rate(person: float, n_wait: int, n_cross: int, flow_lane: float) -> float:
        """exp(x beta) of the waiting hazard: cumulative hazard = frailty * rate * t ** shape."""
        y = C.VIOL_YANG
        return math.exp(y["w_const"] + person + y["w_n_wait"] * n_wait + y["w_n_cross"] * n_cross + y["w_flow"] * flow_lane)

    def _yang_violators(self, ts, crossing_id: str, persons: Sequence[Tuple[str, float]], now: float):
        """Persons of one crosswalk that cross on red in this step; (count, largest step probability, nan)."""
        st = self._zhu_sig.get(ts.id)
        if st is None:
            st = self._zhu_sig[ts.id] = self._zhu_signal_init(ts)
        if st["green"]:
            return 0, 0.0, float("nan")
        dt = self._dt(ts)
        key = (str(ts.id), crossing_id)
        vol = self._zhu_vol.get(key)
        volume = sum(vol) * vol.maxlen / len(vol) if vol else 0.0                      # vehicles over the crosswalk per cycle
        flow_lane = volume / self._zhu_lanes(crossing_id) / (float(ts.cycle_length) / 60.0)
        recent = self.__dict__.setdefault("_yang_recent", {}).setdefault(key, deque())   # (time, persons) that crossed on red
        seen_all = self.__dict__.setdefault("_yang_seen", {})
        shape = float(C.VIOL_YANG["w_shape"])
        gone = set()
        for pid, wait in persons:
            d = self._violated_at.get(pid)
            if d is not None and wait >= d:
                gone.add(pid)
        n_viol, p_max = 0, 0.0
        for pid, wait in persons:
            done_at = self._violated_at.get(pid)
            if done_at is not None:
                if wait >= done_at:              # still the same wait: already counted
                    continue
                del self._violated_at[pid]       # a new wait started
            seen = seen_all.get(pid)
            cross = False
            if seen is None or seen[2] != crossing_id or wait < seen[0] or now - seen[3] > dt + 1e-6:
                # first step of this wait: the decision on arrival
                n_wait = sum(1 for q, w in persons if w > wait and q not in gone)
                try:
                    t_cross = float(ts.sumo.lane.getLength(f"{crossing_id}_0")) / max(float(ts.sumo.person.getMaxSpeed(pid)), 0.1)
                except Exception:
                    t_cross = 2.0 * dt
                n_cross = sum(n for t, n in recent if now - wait - t < t_cross and t <= now - wait + 1e-6)
                xl, xw = self._yang_person(pid)
                p = 1.0 / (1.0 + math.exp(-self.yang_arrival_logit(xl, n_wait, n_cross, flow_lane)))
                k = self._zhu_count[pid] = self._zhu_count.get(pid, 0) + 1     # one random number per arrival
                self._zhu_arrivals += 1
                self._zhu_p_sum += p
                if C.VIOL_YANG_DUMP:
                    with open(C.VIOL_YANG_DUMP, "a") as fh:
                        fh.write(f"{flow_lane:.4f} {n_wait} {n_cross} {p:.4f}\n")
                cross = bool(C.VIOL_YANG_ARRIVAL) and self._common_uniform(k, f"yang|{pid}") < p
                rate = self._person_frailty(pid) * self.yang_wait_rate(xw, n_wait, n_cross, flow_lane)
                seen = (0.0, rate, crossing_id, now, k)
                p_max = max(p_max, p)
            if not cross:
                # waiting: Weibull hazard over the waiting time since the last step
                rate, k = seen[1], seen[4]
                dh = rate * (max(wait, 0.0) ** shape - max(seen[0], 0.0) ** shape)
                p = 1.0 - math.exp(-max(dh, 0.0) * max(float(self.cfg.hazard_multiplier), 0.0))
                p_max = max(p_max, p)
                cross = self._common_uniform(self._step_key(now), f"yangw|{k}|{pid}") < p
            seen_all[pid] = (wait, seen[1], crossing_id, now, seen[4])
            if cross:
                n_viol += 1
                self._violated_at[pid] = wait
        while recent and now - recent[0][0] > 60.0:
            recent.popleft()
        if n_viol > 0:
            recent.append((now, n_viol))
        return n_viol, p_max, float("nan")

    # ── liu2022 (model A): Liu, Alsaleh & Sayed 2022, Weibull accelerated failure time, waiting time only ──

    def _ped_green(self, ts) -> bool:
        st = self._zhu_sig.get(ts.id)
        if st is None:
            st = self._zhu_sig[ts.id] = self._zhu_signal_init(ts)
        return bool(st["green"])

    @staticmethod
    def liu_survival(wait: float) -> float:
        """P(a person has not crossed on red after waiting wait seconds)."""
        L = C.VIOL_LIU
        mu = L["intercept"] + L["intersection"] + L["ped_volume"] * L["ped_volume_value"]
        return math.exp(-math.exp(-L["shape"] * mu) * max(float(wait), 0.0) ** L["shape"])

    def _liu_violators(self, ts, persons: Sequence[Tuple[str, float]], now: float):
        """Persons of one crosswalk that cross on red in this step; (count, largest step probability, nan)."""
        if self._ped_green(ts):
            return 0, 0.0, float("nan")
        dt = self._dt(ts)
        mult = max(float(self.cfg.hazard_multiplier), 0.0)
        step = self._step_key(now)
        n_viol, p_max = 0, 0.0
        for pid, wait in persons:
            done_at = self._violated_at.get(pid)
            if done_at is not None:
                if wait >= done_at:              # still the same wait: already counted
                    continue
                del self._violated_at[pid]       # a new wait started
            s_prev, s_now = self.liu_survival(max(wait - dt, 0.0)), self.liu_survival(wait)
            p = 1.0 - (s_now / max(s_prev, 1e-300)) ** mult
            p_max = max(p_max, p)
            if self._common_uniform(step, f"liu|{pid}") < p:
                n_viol += 1
                self._violated_at[pid] = wait
        return n_viol, p_max, float("nan")

    # ── yangsun2013 (model A from 12-30): Yang & Sun 2013, logit in the red time and the time to wait ──

    @staticmethod
    def ys_probability(red: float, wait: float) -> float:
        """Paper formula: P(a person crosses on red) for a red of red seconds and a wait of wait seconds."""
        Y = C.VIOL_YS
        z = Y["const"] + Y["red"] * max(float(red), 0.0) + Y["wait"] * max(float(wait), 0.0)
        return 1.0 / (1.0 + math.exp(-z))

    def _ys_violators(self, ts, persons: Sequence[Tuple[str, float]], now: float):
        """Persons of one crosswalk that cross on red in this step; (count, largest step probability, nan).
        Step probability (P_now - P_prev) / (1 - P_prev), P from the red elapsed so far and the wait so far."""
        if self._ped_green(ts):
            return 0, 0.0, float("nan")
        dt = self._dt(ts)
        mult = max(float(self.cfg.hazard_multiplier), 0.0)
        step = self._step_key(now)
        red = max(now - float(self._zhu_sig[ts.id]["red_start"]), 0.0)
        prev = self.__dict__.setdefault("_ys_prev", {})
        if len(prev) > 20000:
            for pid in [p for p, v in prev.items() if now - v[2] > 600.0]:
                del prev[pid]
        n_viol, p_max = 0, 0.0
        for pid, wait in persons:
            done_at = self._violated_at.get(pid)
            if done_at is not None:
                if wait >= done_at:              # still the same wait: already counted
                    continue
                del self._violated_at[pid]       # a new wait started
            seen = prev.get(pid)
            first = seen is None or wait < seen[0] or now - seen[2] > dt + 1e-6
            p_prev = 0.0 if first else seen[1]
            p_now = max(self.ys_probability(red, wait), p_prev)
            prev[pid] = (wait, p_now, now)
            p = 1.0 - (1.0 - (p_now - p_prev) / max(1.0 - p_prev, 1e-12)) ** mult
            p_max = max(p_max, p)
            if self._common_uniform(step, f"ys|{pid}") < p:
                n_viol += 1
                self._violated_at[pid] = wait
        return n_viol, p_max, float("nan")

    # ── kohwong2014 (model C): Koh & Wong 2014, gap acceptance of the pedestrians ready to cross on red ──

    @staticmethod
    def koh_accept_probability(gap: float, after_vehicle: bool) -> float:
        K = C.VIOL_KOH
        z = K["const"] + K["gap"] * min(max(float(gap), 0.0), K["gap_max"]) + (K["after_vehicle"] if after_vehicle else 0.0)
        return 1.0 / (1.0 + math.exp(-z))

    def _koh_violators(self, ts, crossing_id: str, persons: Sequence[Tuple[str, float]], flow: float, now: float):
        """Persons of one crosswalk that cross on red in this step; (count, largest step probability, nan)."""
        if self._ped_green(ts):
            return 0, 0.0, float("nan")
        dt = self._dt(ts)
        step = self._step_key(now)
        seen_all = self.__dict__.setdefault("_koh_seen", {})
        count = self.__dict__.setdefault("_koh_count", {})
        gap = None
        n_viol, p_max = 0, 0.0
        for pid, wait in persons:
            done_at = self._violated_at.get(pid)
            if done_at is not None:
                if wait >= done_at:              # still the same wait: already counted
                    continue
                del self._violated_at[pid]       # a new wait started
            seen = seen_all.get(pid)
            first = seen is None or seen[1] != crossing_id or wait < seen[0] or now - seen[2] > dt + 1e-6
            if first:
                k = count[pid] = count.get(pid, 0) + 1                      # one draw per arrival
                willing = self._common_uniform(k, f"kohw|{pid}") < float(C.VIOL_KOH["share"])
                self._koh_arrivals = getattr(self, "_koh_arrivals", 0) + 1
                self._koh_willing = getattr(self, "_koh_willing", 0) + int(willing)
            else:
                willing, k = seen[3], seen[4]
            seen_all[pid] = (wait, crossing_id, now, willing, k)
            if not willing:
                continue
            if gap is None:
                lanes = self._conflict_lanes_for_crossing(ts, crossing_id)
                gap = min((self._lead_time_to_stop_line(ts, lane) for lane in lanes), default=math.inf)
            p = self.koh_accept_probability(gap, after_vehicle=(flow > 0.0 and not first))
            p_max = max(p_max, p)
            if self._common_uniform(step, f"kohg|{k}|{pid}") < p:
                n_viol += 1
                self._violated_at[pid] = wait
        return n_viol, p_max, float("nan")

    def _effective_conflict_lanes(self, ts, crossing_id: str, step_key: int) -> List[str]:
        """Conflicting lanes whose lead vehicle has to yield (C.VIOL_VEH_EFFECT)."""
        mode = C.VIOL_VEH_EFFECT
        if mode == "none":
            return []
        lanes = self._conflict_lanes_for_crossing(ts, crossing_id)
        if mode == "prob":
            u = self._common_uniform(step_key, f"{crossing_id}|conflict")
            return lanes if u < float(C.VIOL_CONFLICT_P) else []
        if mode == "tta":
            return [lane for lane in lanes if self._lead_time_to_stop_line(ts, lane) < float(C.VIOL_CROSS_LANE_S)]
        return lanes

    @staticmethod
    def _lead_time_to_stop_line(ts, lane: str) -> float:
        """Time the lead (moving) vehicle of an incoming lane needs to reach the stop line; inf if none."""
        sumo = ts.sumo
        try:
            vehicle_ids = list(sumo.lane.getLastStepVehicleIDs(lane))
            lane_len = float(ts.lanes_length.get(lane, sumo.lane.getLength(lane)))
        except Exception:
            return math.inf
        best = math.inf
        lead_pos = -1.0
        for vid in vehicle_ids:
            pos = float(sumo.vehicle.getLanePosition(vid))
            if pos > lead_pos:
                lead_pos = pos
                v = float(sumo.vehicle.getSpeed(vid))
                best = (lane_len - pos) / v if v > 0.1 else math.inf
        return best

    def _per_person_step_probability(self, ts, wait_time: float, flow: float) -> float:
        """Convert the Cox-Weibull cumulative hazard into a one-step risk."""
        dt = self._dt(ts)
        prev_wait = max(float(wait_time) - dt, 0.0)
        h_now = self._integrated_hazard(ts, wait_time, flow)
        h_prev = self._integrated_hazard(ts, prev_wait, flow)
        delta_h = max(h_now - h_prev, 0.0) * max(float(self.cfg.hazard_multiplier), 0.0)
        return 1.0 - math.exp(-delta_h)

    @staticmethod
    def _integrated_hazard(ts, wait_time: float, conflicting_flow: float) -> float:
        if wait_time <= 0.0:
            return 0.0
        lambda_w = max(float(ts.lambda_w), 1e-9)
        k_w = max(float(ts.k_w), 1e-9)
        beta_f = float(ts.beta_f)
        deterrence = math.exp(-beta_f * max(float(conflicting_flow), 0.0))
        return (float(wait_time) / lambda_w) ** k_w * deterrence

    def _common_uniform(self, step: int, crossing_id: str) -> float:
        """Common random number keyed by seed, time step, and crossing id."""
        key = f"{self.seed}|{int(step)}|{crossing_id}".encode("utf-8")
        digest = hashlib.blake2b(key, digest_size=8).digest()
        return int.from_bytes(digest, byteorder="big", signed=False) / float(1 << 64)

    def _step_key(self, sim_time: float) -> int:
        return int(round(float(sim_time) / max(float(self.env.delta_time), 1e-9)))

    # ── IDM-type yielding to the virtual leader at the crosswalk ──

    def step_second(self) -> None:
        """Called after every SUMO second by SumoEnvironment._sumo_step."""
        sumo_env = self.env._walk_to_sumo_env()
        for ts in sumo_env.traffic_signals.values():
            self._count_departures(ts)
            if C.VIOL_MODEL in ("zhu2021", "yang2015_joint", "liu2022", "kohwong2014", "yangsun2013"):
                self._zhu_track_signal(ts, float(sumo_env.sim_step))
        if not self.active:
            return
        now = float(sumo_env.sim_step)
        self._apply_constraints(now)

    # ── measured conflicting flow f_{i,z}(t) ──

    def _dt(self, ts) -> float:
        return float(getattr(ts, "delta_time", getattr(self.env, "delta_time", C.DELTA_TIME)) or C.DELTA_TIME)

    def _init_flow_tracking(self, ts) -> None:
        """Movements (incoming lane, outgoing edge) whose path conflicts with each crosswalk."""
        sumo = ts.sumo
        try:
            controlled_links = sumo.trafficlight.getControlledLinks(ts.id)
        except Exception:
            controlled_links = []
        links = []
        for group in controlled_links:
            for link in group:
                if not link or len(link) < 2 or not link[0] or link[0].startswith(":"):
                    continue
                in_lane, out_lane = link[0], link[1]
                via = link[2] if len(link) > 2 else ""
                shape = self._lane_shape(sumo, via) or (self._lane_shape(sumo, in_lane) + self._lane_shape(sumo, out_lane))
                try:
                    out_edge = sumo.lane.getEdgeID(out_lane)
                except Exception:
                    continue
                links.append((in_lane, out_edge, shape))
        in_lanes = sorted({l for l, _e, _s in links})
        self._in_lanes[str(ts.id)] = in_lanes
        for crossing_id in ts.crossing_ids:
            cshape = self._lane_shape(sumo, f"{crossing_id}_0") or self._lane_shape(sumo, crossing_id)
            moves = set()
            if cshape:
                for in_lane, out_edge, shape in links:
                    if shape and self._polyline_distance(shape, cshape) <= self.cfg.conflict_distance_m:
                        moves.add((in_lane, out_edge))
            self._move_cache[(str(ts.id), crossing_id)] = moves
            self._flow_count[(str(ts.id), crossing_id)] = 0
        for lane in in_lanes:
            try:
                self._prev_on_lane[lane] = set(sumo.lane.getLastStepVehicleIDs(lane))
            except Exception:
                self._prev_on_lane[lane] = set()

    def _count_departures(self, ts) -> None:
        """Vehicles that left an incoming lane since the last second crossed the stop line."""
        sumo = ts.sumo
        tid = str(ts.id)
        for lane in self._in_lanes.get(tid, []):
            try:
                now_ids = set(sumo.lane.getLastStepVehicleIDs(lane))
                in_edge = sumo.lane.getEdgeID(lane)
            except Exception:
                continue
            gone = self._prev_on_lane.get(lane, set()) - now_ids
            self._prev_on_lane[lane] = now_ids
            for vid in gone:
                try:
                    road = sumo.vehicle.getRoadID(vid)
                    if road == in_edge:          # lane change on the same approach
                        continue
                    if road.startswith(":"):     # inside the junction: next edge on the route
                        route = sumo.vehicle.getRoute(vid)
                        out_edge = route[sumo.vehicle.getRouteIndex(vid) + 1]
                    else:
                        out_edge = road
                except Exception:
                    continue
                for crossing_id in ts.crossing_ids:
                    key = (tid, crossing_id)
                    if (lane, out_edge) in self._move_cache.get(key, ()):
                        self._flow_count[key] += 1

    def _take_flow(self, ts, crossing_id: str, now: float) -> float:
        """f_{i,z} over the interval that just ended (veh/min); resets the counter."""
        key = (str(ts.id), crossing_id)
        n = self._flow_count.get(key, 0)
        self._flow_count[key] = 0
        f = n * 60.0 / self._dt(ts)
        self.flow_log.append((now, str(ts.id), crossing_id, f))
        return f

    def _apply_constraints(self, now: float) -> None:
        keep = []
        for c in self.active:
            if now >= c["until"] - 1e-9:
                continue
            keep.append(c)
            self._yield_first_vehicle(c, now)
        self.active = keep

    def idm_yield_decel(self, speed: float, gap: float) -> float:
        """d = min(b_max, a [(G*/G)^2 - 1]_+), virtual leader at rest."""
        cfg = self.cfg
        v = max(float(speed), 0.0)
        g = max(float(gap), 0.1)
        g_star = cfg.g0 + v * cfg.tau_cf + v * v / (2.0 * math.sqrt(cfg.a_cf * cfg.b_comf))
        return min(cfg.b_max, cfg.a_cf * max((g_star / g) ** 2 - 1.0, 0.0))

    def _yield_first_vehicle(self, c: Dict, now: float) -> None:
        ts, lane = c["ts"], c["lane"]
        sumo = ts.sumo
        try:
            vehicle_ids = list(sumo.lane.getLastStepVehicleIDs(lane))
        except Exception:
            return
        if not vehicle_ids:
            return
        lane_len = float(ts.lanes_length.get(lane, sumo.lane.getLength(lane)))
        lead, lead_pos = None, -1.0
        for vid in vehicle_ids:
            try:
                pos = float(sumo.vehicle.getLanePosition(vid))
            except Exception:
                continue
            if pos > lead_pos:
                lead, lead_pos = vid, pos
        if lead is None:
            return
        speed = float(sumo.vehicle.getSpeed(lead))
        decel = self.idm_yield_decel(speed, lane_len - lead_pos)
        if decel <= 0.0 or speed <= 0.0:
            return
        try:
            sumo.vehicle.slowDown(lead, max(speed - decel * 1.0, 0.0), 1.0)
        except Exception:
            return
        ev = c["event"]
        if lead not in ev["_veh"]:
            ev["_veh"].add(lead)
            ev["vehicles_slowed"] = len(ev["_veh"])
            ev["vehicle_ids"] = " ".join(sorted(ev["_veh"]))
            self.num_vehicle_slowdowns += 1
        ev["max_decel"] = max(ev["max_decel"], decel)
        self.max_yield_decel = max(self.max_yield_decel, decel)

    def _conflict_lanes_for_crossing(self, ts, crossing_id: str) -> List[str]:
        key = (str(ts.id), str(crossing_id))
        cached = self._conflict_lane_cache.get(key)
        if cached is not None:
            return cached

        sumo = ts.sumo
        crossing_shape = self._lane_shape(sumo, f"{crossing_id}_0") or self._lane_shape(sumo, crossing_id)
        lanes = set()
        if crossing_shape:
            try:
                controlled_links = sumo.trafficlight.getControlledLinks(ts.id)
            except Exception:
                controlled_links = []
            for link_group in controlled_links:
                for link in link_group:
                    if not link:
                        continue
                    in_lane = link[0] if len(link) > 0 else ""
                    out_lane = link[1] if len(link) > 1 else ""
                    via_lane = link[2] if len(link) > 2 else ""
                    path_shape = self._lane_shape(sumo, via_lane)
                    if not path_shape:
                        path_shape = self._lane_shape(sumo, in_lane) + self._lane_shape(sumo, out_lane)
                    if in_lane and path_shape and self._polyline_distance(path_shape, crossing_shape) <= self.cfg.conflict_distance_m:
                        lanes.add(in_lane)

        if not lanes:
            lanes.update(getattr(ts, "lanes", []))
        ordered = [lane for lane in getattr(ts, "lanes", []) if lane in lanes]
        self._conflict_lane_cache[key] = ordered
        return ordered

    @staticmethod
    def _lane_shape(sumo, lane_id: str) -> List[Tuple[float, float]]:
        if not lane_id:
            return []
        try:
            return [(float(x), float(y)) for x, y in sumo.lane.getShape(lane_id)]
        except Exception:
            return []

    @classmethod
    def _polyline_distance(
        cls,
        a: Sequence[Tuple[float, float]],
        b: Sequence[Tuple[float, float]],
    ) -> float:
        if not a or not b:
            return float("inf")
        if len(a) == 1 and len(b) == 1:
            return math.hypot(a[0][0] - b[0][0], a[0][1] - b[0][1])
        if len(a) == 1:
            return min(cls._point_segment_distance(a[0], b[j], b[j + 1]) for j in range(len(b) - 1))
        if len(b) == 1:
            return min(cls._point_segment_distance(b[0], a[i], a[i + 1]) for i in range(len(a) - 1))
        return min(
            cls._segment_distance(a[i], a[i + 1], b[j], b[j + 1])
            for i in range(len(a) - 1)
            for j in range(len(b) - 1)
        )

    @classmethod
    def _segment_distance(cls, a, b, c, d) -> float:
        if cls._segments_intersect(a, b, c, d):
            return 0.0
        return min(
            cls._point_segment_distance(a, c, d),
            cls._point_segment_distance(b, c, d),
            cls._point_segment_distance(c, a, b),
            cls._point_segment_distance(d, a, b),
        )

    @classmethod
    def _segments_intersect(cls, a, b, c, d) -> bool:
        def orient(p, q, r):
            return (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])

        def on_segment(p, q, r):
            return (
                min(p[0], r[0]) - 1e-9 <= q[0] <= max(p[0], r[0]) + 1e-9
                and min(p[1], r[1]) - 1e-9 <= q[1] <= max(p[1], r[1]) + 1e-9
            )

        o1, o2 = orient(a, b, c), orient(a, b, d)
        o3, o4 = orient(c, d, a), orient(c, d, b)
        if o1 * o2 < 0.0 and o3 * o4 < 0.0:
            return True
        if abs(o1) <= 1e-9 and on_segment(a, c, b):
            return True
        if abs(o2) <= 1e-9 and on_segment(a, d, b):
            return True
        if abs(o3) <= 1e-9 and on_segment(c, a, d):
            return True
        if abs(o4) <= 1e-9 and on_segment(c, b, d):
            return True
        return False

    @staticmethod
    def _point_segment_distance(p, a, b) -> float:
        px, py = p
        ax, ay = a
        bx, by = b
        dx, dy = bx - ax, by - ay
        denom = dx * dx + dy * dy
        if denom <= 1e-12:
            return math.hypot(px - ax, py - ay)
        t = max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / denom))
        qx, qy = ax + t * dx, ay + t * dy
        return math.hypot(px - qx, py - qy)

    def export_events(self) -> List[Dict]:
        return [{k: v for k, v in e.items() if not k.startswith("_")} for e in self.events]

    def events_per_agent(self) -> Dict[str, int]:
        return dict(Counter(str(e["agent_id"]) for e in self.events))

    def summary(self) -> Dict[str, float]:
        return {
            "risk_events": int(self.num_events),
            "risk_vehicle_slowdowns": int(self.num_vehicle_slowdowns),
            "risk_conflicts": int(self.num_conflicts),
            "risk_violators": int(self.num_violators),
            "risk_red_arrivals": int(self._zhu_arrivals),                        # zhu2021: persons who arrived on red
            "risk_mean_p": float(self._zhu_p_sum) / max(self._zhu_arrivals, 1),  # zhu2021: mean model probability
            "risk_events_per_hour": float(self.num_events) * 3600.0 / max(self.horizon_seconds, 1.0),
            "risk_max_yield_decel": float(self.max_yield_decel),
            "risk_mean_flow_veh_min": (
                sum(f for *_r, f in self.flow_log) / len(self.flow_log) if self.flow_log else 0.0
            ),
            "risk_max_flow_veh_min": max((f for *_r, f in self.flow_log), default=0.0),
            "risk_slowdowns_per_event": (
                float(self.num_vehicle_slowdowns) / float(self.num_events)
                if self.num_events
                else 0.0
            ),
        }


class VehicleRedRunning:
    """Vehicle red-light running at the end of yellow / start of red.

    A share of drivers (decided by a hash of omega seed and vehicle id, so the
    same drivers in every method) ignore yellow and keep driving for tau s into
    red (SUMO junction-model parameters jmDriveAfterYellowTime /
    jmDriveAfterRedTime); tau ~ Exp(mean) capped.  A violation is a vehicle that
    enters a signal-controlled movement (its first internal lane) while that
    movement shows red.  Counted every simulation second; only the first
    tau_max + 1 s of each red are checked, since nobody enters later.
    Vehicles already in the network (warm-up) are assigned on creation.
    """

    def __init__(self, env, seed: int, share: float = C.VEH_RLR_SHARE,
                 tau_mean: float = C.VEH_RLR_TAU_MEAN, tau_max: float = C.VEH_RLR_TAU_MAX):
        self.env = env
        self.seed = int(seed)
        self.share = float(share)
        self.tau_mean = float(tau_mean)
        self.tau_max = float(tau_max)
        self.num_events = 0
        self.num_aggressive = 0
        self.num_entries = 0          # vehicle entries into signal-controlled movements (denominator)
        self._on_via: Dict[Tuple[str, int], set] = {}
        self._types: set = set()
        self.events: List[Dict] = []
        sumo_env = env._walk_to_sumo_env()
        self.sumo = sumo_env.sumo
        self._links: Dict[str, List[Tuple[int, str]]] = {}   # ts -> [(link index, via lane)]
        self._red_since: Dict[Tuple[str, int], float] = {}
        self._seen: Dict[Tuple[str, int], set] = {}
        self._prev_state: Dict[str, str] = {}
        self._agg: Dict[str, Tuple[str, str]] = {}            # "end" mode: vehicle -> (normal type, red-running type)
        self._typed: Dict[str, Tuple[str, int]] = {}          # vehicles that currently have the red-running type -> link
        self._in_lane: Dict[Tuple[str, int], str] = {}
        self._yellow_since: Dict[Tuple[str, int], float] = {}
        self._yellow_time = float(getattr(sumo_env, "yellow_time", C.YELLOW_TIME))
        for ts_id in sumo_env.traffic_signals:
            links = []
            for idx, group in enumerate(self.sumo.trafficlight.getControlledLinks(ts_id)):
                if group and group[0][2] and not self.sumo.lane.getAllowed(group[0][0]) == ["pedestrian"]:
                    links.append((idx, group[0][2]))
                    self._in_lane[(ts_id, idx)] = group[0][0]
            self._links[ts_id] = links
            self._prev_state[ts_id] = self.sumo.trafficlight.getRedYellowGreenState(ts_id)
        for vid in self.sumo.vehicle.getIDList():
            self._assign(vid)
        sumo_env.step_callbacks.append(self.step_second)

    def _uniform(self, vid: str, salt: str) -> float:
        h = hashlib.blake2b(f"{self.seed}|{vid}|{salt}".encode(), digest_size=8).digest()
        return (int.from_bytes(h, "big") + 0.5) / 2.0 ** 64

    def _assign(self, vid: str) -> None:
        if self.sumo.vehicle.getVehicleClass(vid) == "pedestrian":
            return
        if self._uniform(vid, "rlr") >= self.share:
            return
        tau = min(self.tau_max, -self.tau_mean * math.log(self._uniform(vid, "tau")))
        # junction-model parameters can only be set on a vehicle type: one copy
        # of the driver's type per 0.1 s bin of tau
        base = self.sumo.vehicle.getTypeID(vid)
        k = max(1, int(round(tau * 10)))
        new = f"{base}__rlr{k:02d}"
        if new not in self._types:
            if new not in self.sumo.vehicletype.getIDList():
                self.sumo.vehicletype.copy(base, new)
                self.sumo.vehicletype.setParameter(new, "junctionModel.jmDriveAfterYellowTime", "3600")
                self.sumo.vehicletype.setParameter(new, "junctionModel.jmDriveAfterRedTime", f"{k / 10:.1f}")
            self._types.add(new)
        self.num_aggressive += 1
        if C.VEH_RLR_YELLOW == "end":
            # 12-28: the driver obeys yellow like everybody else; it gets the red-running type only while it is still
            # moving at the end of yellow or in the first seconds of red (see step_second)
            self._agg[vid] = (base, new)
            return
        self.sumo.vehicle.setType(vid, new)

    def step_second(self) -> None:
        for vid in self.sumo.simulation.getDepartedIDList():
            self._assign(vid)
        now = float(self.sumo.simulation.getTime())
        for ts_id, links in self._links.items():
            state = self.sumo.trafficlight.getRedYellowGreenState(ts_id)
            prev = self._prev_state[ts_id]
            for idx, via in links:
                key = (ts_id, idx)
                s = state[idx]
                on = set(self.sumo.lane.getLastStepVehicleIDs(via))
                self.num_entries += len(on - self._on_via.get(key, set()))
                self._on_via[key] = on
                if s in "rR" and prev[idx] not in "rR":
                    self._red_since[key] = now
                if C.VEH_RLR_YELLOW == "end":
                    if s in "yY" and prev[idx] not in "yY":
                        self._yellow_since[key] = now
                    window = ((s in "yY" and now - self._yellow_since.get(key, now) >= self._yellow_time - 1.0 - 1e-6)
                              or (s in "rR" and now - self._red_since.get(key, -1e9) <= self.tau_max + 1.0))
                    if window:
                        for vid in self.sumo.lane.getLastStepVehicleIDs(self._in_lane[key]):
                            t = self._agg.get(vid)
                            if t is not None and vid not in self._typed and self.sumo.vehicle.getSpeed(vid) >= C.VEH_RLR_MIN_SPEED:
                                self.sumo.vehicle.setType(vid, t[1]); self._typed[vid] = key
                    else:
                        for vid in [v for v, k in self._typed.items() if k == key]:
                            del self._typed[vid]
                            try:
                                self.sumo.vehicle.setType(vid, self._agg[vid][0])
                            except Exception:
                                pass                      # the vehicle has left the network
                if s in "yY":
                    # vehicles entering on yellow are legal; remember them
                    self._seen[key] = set(on)
                elif s in "rR" and now - self._red_since.get(key, -1e9) <= self.tau_max + 1.0:
                    seen = self._seen.setdefault(key, set())
                    for vid in on:
                        if vid not in seen:
                            seen.add(vid)
                            self.num_events += 1
                            self.events.append({"agent_id": ts_id, "time": now, "vehicle": vid,
                                                "after_red_s": now - self._red_since[key]})
                elif s in "gG":
                    self._seen.pop(key, None)
            self._prev_state[ts_id] = state

    def events_per_agent(self) -> Dict[str, int]:
        return dict(Counter(str(e["agent_id"]) for e in self.events))

    def summary(self) -> Dict[str, float]:
        return {"veh_red_runs": int(self.num_events), "veh_aggressive_drivers": int(self.num_aggressive),
                "veh_movement_entries": int(self.num_entries),
                "veh_red_runs_per_1000_entries": 1000.0 * self.num_events / max(self.num_entries, 1)}
