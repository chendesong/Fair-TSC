"""One SUMO episode on one omega, shared by training, the NC record,
the IPPO convergence check and val/test evaluation.

Records RAW per-intersection, per-step quantities ([N_step, N], agent order =
env.agent_ids) so sacrifice gaps and all evaluation metrics are computed from
the same data.
"""

from __future__ import annotations

import copy

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np
import torch

import config as C
from violation_model import RiskConfig, RiskEventInjector, VehicleRedRunning


def default_risk_config() -> RiskConfig:
    """Violation-layer settings (unchanged defaults of the previous code)."""
    return RiskConfig()


@dataclass
class EpisodeRecord:
    omega_id: int
    n_steps: int
    raw_rewards: np.ndarray                    # [T, N]  R_i(t), persons (negative)
    train_rewards: Optional[np.ndarray] = None  # [T, N]  reward fed to PPO before scaling
    measures: Dict[str, np.ndarray] = field(default_factory=dict)  # name -> [T, N]
    risk_summary: Dict[str, float] = field(default_factory=dict)
    risk_events_per_agent: Dict[str, int] = field(default_factory=dict)
    risk_events: List[Dict] = field(default_factory=list)
    veh_rlr_per_agent: Dict[str, int] = field(default_factory=dict)
    cycle_logs: Dict[str, List[dict]] = field(default_factory=dict)
    control_counters: Dict[str, Dict[str, int]] = field(default_factory=dict)
    sim_metrics: Dict[str, float] = field(default_factory=dict)
    final_obs: Optional[Dict[str, np.ndarray]] = None
    clear: Dict[str, float] = field(default_factory=dict)   # whole run incl. clearing phase (evaluation only)


def _critic_batch(env, obs, critic_input: str, device):
    if critic_input == "global":
        g = env.get_global_obs(obs)
        return g, torch.from_numpy(np.tile(g, (env.num_agents, 1))).to(device)
    if critic_input == "local":
        loc = np.stack([obs[a] for a in env.agent_ids])
        return None, torch.from_numpy(loc).to(device)
    raise ValueError(critic_input)


def shaped_reward(raw: np.ndarray, snap, kind: str, coef: float, dt: float) -> np.ndarray:
    """Training reward of the scale grid (12-16), per intersection [N]; raw = -(person queue).

    inter_sq   : raw - coef * (person queue of the intersection)^2
    phase_sq   : raw - coef * sum over NS, EW, PED of (person queue of the phase)^2
    wait_sum   : -coef * sum of the individual waiting times (replaces the queue reward)
    phase_wait : -coef * sum over the phases of the mean waiting time per waiting person (replaces the queue reward)
    """
    if kind == "inter_sq":
        return raw - coef * raw ** 2
    if kind == "phase_sq":
        q = np.asarray(snap["phase_wait_sum"], dtype=np.float64) / dt
        q = q * np.asarray([C.PSI_OCC, C.PSI_OCC, 1.0])
        return raw - coef * (q ** 2).sum(axis=1)
    if kind == "wait_sum":
        return -coef * np.asarray(snap["wait_s1"], dtype=np.float64)
    if kind == "phase_wait":
        s, c = np.asarray(snap["ph_wait_s1"], dtype=np.float64), np.asarray(snap["ph_wait_n"], dtype=np.float64)
        return -coef * np.divide(s, c, out=np.zeros_like(s), where=c > 0).sum(axis=1)
    raise ValueError(f"unknown reward shape {kind!r}")


def run_episode(
    env,
    actor,
    omega,
    device,
    *,
    critic=None,
    critic_input: str = "global",
    buffer=None,
    deterministic: bool = False,
    violations: bool = C.VIOLATIONS_ENABLED,
    risk_cfg: Optional[RiskConfig] = None,
    abs_queue_sigma: Optional[float] = None,
    log_reward: bool = False,
    wait_sq_sigma: Optional[float] = None,
    measure: str = "none",
    phase_wait: bool = False,
    shape: Optional[tuple] = None,
    grid=None,
    grid_coef: float = 0.0,
    grid_base_coef: float = 0.0,
    suff_pen: Optional[tuple] = None,
    stop_when_empty_after: Optional[int] = None,
) -> EpisodeRecord:
    """Run one full episode of ``actor`` on ``omega``.

    buffer   : if given, transitions are stored for PPO (critic required).
    measure  : "none" | "basic" (veh/ped queue, lane q^2) | "detailed"
               (adds pedestrian and vehicle waiting maxima and the per-phase
               waits below).
    phase_wait : record phase_wait_sum / phase_wait_cnt [T, N, 3] (waits of
               queued persons per phase NS, EW, PED) for the intra-intersection
               fairness cost.
    abs_queue_sigma : FairSignal-style shaping, training reward becomes
               R_i - sigma * (sum_l q_l^2 + sum_z (q^p_z)^2) over vehicle
               lanes l and crosswalks z (abs_queue fairness type only).
    log_reward : proportional fairness, training reward becomes
               -REWARD_SCALE * log(1 + person queue_i) (raw rewards unchanged).
    stop_when_empty_after : evaluation with a clearing phase; after this many steps the episode ends
               as soon as no vehicle or pedestrian from the window is left; pedestrians
               who appear later are removed (vehicle demand must already stop in the route file).
    wait_sq_sigma : individual waits, training reward becomes R_i - sigma * sum over the waiting
               vehicles and pedestrians of intersection i of (wait / WAIT_SQ_REF)^2.
    """
    if shape is not None or grid is not None or suff_pen is not None:
        measure = "detailed"
    if grid is not None:
        grid.reset()
    obs = env.reset(omega=omega)
    injector = None
    if violations:
        injector = RiskEventInjector(
            env, risk_cfg or default_risk_config(), seed=int(omega.sumo_seed), horizon_seconds=env.num_seconds
        )
    rlr = VehicleRedRunning(env, seed=int(omega.sumo_seed)) if C.VEH_RLR else None
    need_lane_sq = abs_queue_sigma is not None
    if need_lane_sq and measure == "none":
        measure = "basic"

    raw_rows, train_rows = [], []
    meas_rows: Dict[str, List[np.ndarray]] = {}
    idx_b = torch.arange(env.num_agents, device=device)
    done = False
    n = 0
    keep_persons = None
    viol_prev = np.zeros(env.num_agents, dtype=np.float64)     # violations per intersection so far (violations in the reward)
    window = None
    while not done:
        local_b = torch.from_numpy(np.stack([obs[a] for a in env.agent_ids])).to(device)
        with torch.no_grad():
            action, logprob = actor.act(local_b, idx_b, deterministic=deterministic)
            if critic is not None:
                critic_obs, critic_b = _critic_batch(env, obs, critic_input, device)
                value = critic(critic_b, idx_b)
        action_dict = {a: int(action[i].item()) for i, a in enumerate(env.agent_ids)}
        next_obs, _scaled, _cp, _cs, done, _info = env.step(action_dict)
        if stop_when_empty_after is not None and n + 1 == stop_when_empty_after:
            # end of the control window: freeze the window statistics (same point as an episode without clearing)
            window = {
                "risk_summary": dict(injector.summary()) if injector is not None else None,
                "risk_per_agent": dict(injector.events_per_agent()) if injector is not None else None,
                "rlr_summary": dict(rlr.summary()) if rlr is not None else None,
                "rlr_per_agent": dict(rlr.events_per_agent()) if rlr is not None else None,
                "sim_metrics": dict(env.get_simulation_progress_metrics()),
            }
        if injector is not None and not done:
            injector.apply()

        raw = np.asarray([env.last_raw_rewards[a] for a in env.agent_ids], dtype=np.float64)
        snap = env.intersection_snapshot(detailed=(measure == "detailed")) if measure != "none" else {}
        if phase_wait and "phase_wait_sum" not in snap:
            snap.update(env.phase_wait_snapshot())
        for key, val in snap.items():
            meas_rows.setdefault(key, []).append(val)
        train_r = raw - float(abs_queue_sigma) * snap["lane_q_sq"] if need_lane_sq else raw
        if log_reward:
            train_r = -float(C.REWARD_SCALE) * np.log1p(np.maximum(-raw, 0.0))
        if wait_sq_sigma is not None:
            train_r = raw - float(wait_sq_sigma) * env.wait_sq_snapshot(C.WAIT_SQ_REF)
        if shape is not None:
            train_r = shaped_reward(raw, snap, shape[0], float(shape[1]), float(env.delta_time))
        if suff_pen is not None:          # (pedestrian line [N] or number, vehicle line, coef)
            pl = np.broadcast_to(np.asarray(suff_pen[0], dtype=np.float64), raw.shape)
            e = np.maximum(snap["ped_wait_max"] - pl, 0.0) / pl
            if suff_pen[1] > 0:
                e = e + np.maximum(snap["veh_wait_max"] - float(suff_pen[1]), 0.0) / float(suff_pen[1])
            train_r = raw - float(suff_pen[2]) * e
        if grid is not None:
            pen = float(grid_coef) * grid.step(raw, snap)
            base = -float(grid_base_coef) * snap["wait_s1"] if grid_base_coef > 0 else raw     # linear-wait base (12-21)
            train_r = -pen if grid.replace else base - pen
        if injector is not None and C.VIOL_REWARD_COEF > 0:        # violations in the reward (12-28)
            ev = injector.events_per_agent()
            viol_now = np.asarray([ev.get(str(a), 0) for a in env.agent_ids], dtype=np.float64)
            train_r = train_r - float(C.VIOL_REWARD_COEF) * (viol_now - viol_prev)
            viol_prev = viol_now
        raw_rows.append(raw)
        train_rows.append(train_r)

        if buffer is not None:
            for i, a in enumerate(env.agent_ids):
                c_obs = critic_obs if critic_input == "global" else obs[a]
                buffer.add(
                    agent_id=a,
                    local_obs=obs[a],
                    global_obs=c_obs,
                    action=int(action[i].item()),
                    logprob=float(logprob[i].item()),
                    reward=float(train_r[i]) / C.REWARD_SCALE,
                    value=float(value[i].item()),
                    done=done,
                )
        if next_obs:
            obs = next_obs
        n += 1
        if window is not None and "cycle_logs" not in window:
            window["cycle_logs"] = copy.deepcopy(env.cycle_logs())
            window["control_counters"] = copy.deepcopy(env.control_counters())
        if stop_when_empty_after is not None and n >= stop_when_empty_after and not done:
            # clearing phase: pedestrians who appear after the window are taken out at once (pedestrian
            # flows cannot be cut in the route file without shifting earlier departures)
            sim = env.sumo_env.sumo
            present = set(sim.person.getIDList())
            if keep_persons is None:
                keep_persons = present
            for pid in present - keep_persons:
                sim.person.remove(pid)
            keep_persons &= present
            if not keep_persons and sim.vehicle.getIDCount() == 0 and not sim.simulation.getPendingVehicles():
                break

    rec = EpisodeRecord(
        omega_id=int(omega.omega_id),
        n_steps=n,
        raw_rewards=np.stack(raw_rows),
        train_rewards=np.stack(train_rows),
        measures={k: np.stack(v) for k, v in meas_rows.items()},
        cycle_logs=env.cycle_logs(),
        control_counters=env.control_counters(),
        sim_metrics=env.get_simulation_progress_metrics(),
        final_obs=obs,
    )
    if injector is not None:
        rec.risk_summary = injector.summary()
        rec.risk_events_per_agent = injector.events_per_agent()
        rec.risk_events = injector.export_events()
    else:
        rec.risk_summary = {"risk_events": 0, "risk_vehicle_slowdowns": 0}
    if rlr is not None:
        rec.risk_summary.update(rlr.summary())
        rec.veh_rlr_per_agent = rlr.events_per_agent()
    if window is not None:
        rec.clear = {
            "violations": float(rec.risk_summary.get("risk_events", 0)),
            "violators": float(rec.risk_summary.get("risk_violators", 0)),
            "veh_red_runs": float(sum(rec.veh_rlr_per_agent.values())),
            "arrived": float(rec.sim_metrics.get("arrived_total", 0.0)),
            "veh_left": float(rec.sim_metrics.get("active_vehicles_end", 0.0)) + float(rec.sim_metrics.get("pending_vehicles_end", 0.0)),
        }
        if window["risk_summary"] is not None:
            rec.risk_summary = window["risk_summary"]
            rec.risk_events_per_agent = window["risk_per_agent"]
        if window["rlr_summary"] is not None:
            rec.risk_summary.update(window["rlr_summary"])
            rec.veh_rlr_per_agent = window["rlr_per_agent"]
        rec.sim_metrics = window["sim_metrics"]
        rec.cycle_logs = window["cycle_logs"]
        rec.control_counters = window["control_counters"]
    return rec


def finish_buffer(buffer, env, critic, rec: EpisodeRecord, critic_input: str, device) -> Dict[str, float]:
    """Reward normalisation (paper Table: per-episode uncentred std scaling,
    clip) and GAE with the unshaped critic targets."""
    if C.REWARD_NORMALIZE:
        reward_norm = buffer.normalize_rewards(
            center=C.REWARD_NORM_CENTER, clip=C.REWARD_NORM_CLIP, eps=C.REWARD_NORM_EPS
        )
    else:
        reward_norm = {"reward_norm_enabled": 0, "reward_norm_mean": 0.0, "reward_norm_std": 1.0}
    idx_b = torch.arange(env.num_agents, device=device)
    with torch.no_grad():
        _, critic_b = _critic_batch(env, rec.final_obs, critic_input, device)
        v = critic(critic_b, idx_b).cpu().numpy()
    last_v = {a: float(v[i]) for i, a in enumerate(env.agent_ids)}
    buffer.compute_gae(last_v, gamma=C.GAMMA, gae_lambda=C.GAE_LAMBDA, device=device)
    return reward_norm


def phase_duration_stats(cycle_logs: Dict[str, List[dict]], agent_ids, num_phases: int = 3) -> Dict[str, Dict]:
    """Per intersection: min / max / mean green seconds of each phase over cycles."""
    out = {}
    for a in agent_ids:
        logs = cycle_logs.get(a, [])
        stats = {}
        for p in range(num_phases):
            vals = np.asarray([c.get(f"green_{p}", 0.0) for c in logs], dtype=np.float64)
            stats[f"phase{p}_green_min"] = float(vals.min()) if vals.size else float("nan")
            stats[f"phase{p}_green_max"] = float(vals.max()) if vals.size else float("nan")
            stats[f"phase{p}_green_mean"] = float(vals.mean()) if vals.size else float("nan")
        stats["num_cycles"] = len(logs)
        out[a] = stats
    return out
