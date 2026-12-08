"""Risk-aware SUMO evaluation with wait-time-driven pedestrian events.

This script is intentionally outside training.  It turns the existing
Cox-Weibull pedestrian violation proxy into stochastic SUMO disruptions:

    pedestrian wait -> P(violation event) -> nearby vehicles slow down

The resulting efficiency loss is then measured from SUMO dynamics rather than
being added as a post-hoc scalar penalty.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass, asdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

import config as C
from evaluate import (
    MetricsCollector,
    attach_tripinfo_metrics,
    compute_deltas_from_rollout,
    evaluate_run,
    load_shared_ue_critic,
    make_tripinfo_sumo_cmd,
    merge_sumo_cmds,
)
from networks import SharedActor
from safety_eval import make_fcd_sumo_cmd, parse_fcd_vehicle_count
from sumo_env import FairTSCEnv


from violation_model import RiskConfig, RiskEventInjector  # noqa: E402,F401  (moved)


def _route_for_demand(demand: str) -> str:
    return os.path.join(C.BASE_DIR, "nets", "4x4grid", f"4x4_{demand}.rou.xml")


def read_event_plan(path: str, delta_time: float = C.DELTA_TIME) -> set[Tuple[int, str]]:
    """Read a prior risk_events.csv as a replayable event schedule."""
    plan: set[Tuple[int, str]] = set()
    with open(path, "r", newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            crossing_id = row.get("crossing_id")
            if not crossing_id:
                continue
            try:
                step = int(round(float(row.get("time", 0.0)) / max(float(delta_time), 1e-9)))
            except (TypeError, ValueError):
                continue
            plan.add((step, crossing_id))
    return plan


def _load_actor(env: FairTSCEnv, ckpt_path: str, actor_key: str, device):
    import torch

    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
    if actor_key not in ckpt:
        raise KeyError(f"Checkpoint missing {actor_key}; keys={sorted(ckpt.keys())}")

    actor = SharedActor(
        local_obs_dim=env.local_obs_dim,
        num_agents=env.num_agents,
        action_dim=env.action_dim,
        hidden=C.ACTOR_HIDDEN,
    ).to(device)
    actor.load_state_dict(ckpt[actor_key])
    actor.eval()
    return actor


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items() if k != "_ema_next"}
    if isinstance(obj, list):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, tuple):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def _resolve_fcd_output(base_path: Optional[str], label: str) -> Optional[str]:
    """Resolve one FCD path per rollout for external SSAM processing."""
    if not base_path:
        return None
    expanded = os.path.abspath(os.path.expanduser(base_path))
    root, ext = os.path.splitext(expanded)
    if ext.lower() == ".xml":
        return f"{root}_{label}{ext}"
    os.makedirs(expanded, exist_ok=True)
    return os.path.join(expanded, f"{label}.fcd.xml")


def run_policy_episode(
    ckpt_path: str,
    route_file: str,
    seed: int,
    risk_cfg: Optional[RiskConfig] = None,
    actor_key: str = "actor_marl",
    event_plan: Optional[set[Tuple[int, str]]] = None,
    num_seconds: Optional[int] = None,
    additional_sumo_cmd: Optional[str] = None,
) -> Dict:
    """Run one deterministic policy rollout, optionally with risk injection."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    env = FairTSCEnv(
        net_file=C.NET_FILE,
        route_file=route_file,
        out_csv_name=None,
        num_seconds=int(num_seconds or C.NUM_SECONDS),
        delta_time=C.DELTA_TIME,
        min_green=C.MIN_GREEN,
        additional_sumo_cmd=additional_sumo_cmd,
    )
    injector = (
        RiskEventInjector(
            env,
            risk_cfg,
            seed=seed,
            event_plan=event_plan,
            horizon_seconds=int(num_seconds or C.NUM_SECONDS),
        )
        if risk_cfg
        else None
    )

    try:
        obs = env.reset(seed=seed)
        actor = _load_actor(env, ckpt_path, actor_key=actor_key, device=device)
        v_ue = load_shared_ue_critic(ckpt_path=ckpt_path, env=env, device=device)

        coll = MetricsCollector()
        rollout = []
        done = False
        while not done:
            global_obs = env.get_global_obs(obs)
            local_b = torch.from_numpy(np.stack([obs[a] for a in env.agent_ids])).to(device)
            idx_b = torch.arange(env.num_agents, device=device)
            with torch.no_grad():
                action, _logp = actor.act(local_b, idx_b, deterministic=True)
            action_dict = {a: int(action[i].item()) for i, a in enumerate(env.agent_ids)}

            next_obs, reward, _cp, _cs, done, info = env.step(action_dict)
            if injector is not None and not done:
                injector.apply()

            rewards_array = np.array([reward[a] for a in env.agent_ids], dtype=np.float32)
            coll.add(info, mean_reward=float(rewards_array.mean()) if rewards_array.size else 0.0)
            rollout.append({"global_obs": global_obs, "rewards_array": rewards_array})
            obs = next_obs

        env_metrics = coll.finalize(env)
        deltas_tn = compute_deltas_from_rollout(
            rollout,
            v_ue=v_ue,
            num_agents=env.num_agents,
            gamma=C.GAMMA,
        )
        result = evaluate_run(deltas_tn, env_metrics, delta_valid=True)
        result.pop("_ema_next", None)
        result["ckpt_path"] = ckpt_path
        result["route_file"] = route_file
        result["seed"] = seed
        result["num_seconds"] = int(num_seconds or C.NUM_SECONDS)
        result["risk_enabled"] = bool(risk_cfg)
        result["event_plan_replay"] = bool(event_plan)
        if injector is not None:
            result.update(injector.summary())
            result["_risk_events"] = injector.events
        return result
    finally:
        env.close()


def write_event_csv(events: List[Dict], path: str) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fields = [
        "time",
        "agent_id",
        "crossing_id",
        "queue",
        "max_wait",
        "p_step",
        "p_event",
        "u_event",
        "vehicles_slowed",
        "vehicle_ids",
        "slowdown_commands",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in events:
            writer.writerow({k: row.get(k) for k in fields})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True, help="Fair-TSC/MAPPO checkpoint path")
    parser.add_argument("--demand", choices=sorted(C.DEMAND_LEVELS), default=C.DEMAND_LEVEL)
    parser.add_argument("--route-file", default=None, help="Override route file")
    parser.add_argument("--seed", type=int, default=C.SEED)
    parser.add_argument("--actor-key", default="actor_marl")
    parser.add_argument("--num-seconds", type=int, default=C.NUM_SECONDS)
    parser.add_argument("--risk-only", action="store_true")
    parser.add_argument("--hazard-multiplier", type=float, default=1.0)
    parser.add_argument(
        "--event-scale",
        type=float,
        default=None,
        help="Deprecated alias for --hazard-multiplier.",
    )
    parser.add_argument("--cooldown-s", type=float, default=10.0)
    parser.add_argument("--upstream-distance-m", type=float, default=45.0)
    parser.add_argument("--conflict-distance-m", type=float, default=6.0)
    parser.add_argument("--comfort-decel-mps2", type=float, default=3.0)
    parser.add_argument("--stop-buffer-m", type=float, default=2.0)
    parser.add_argument("--min-brake-speed-mps", type=float, default=0.5)
    parser.add_argument("--max-vehicles-per-event", type=int, default=4)
    parser.add_argument(
        "--disruption-duration-s",
        type=float,
        default=5.0,
        help="Duration used by slowDown(..., 0, duration) after each violation event.",
    )
    parser.add_argument(
        "--event-plan-in",
        default=None,
        help="Replay a prior risk_events.csv schedule instead of sampling events.",
    )
    parser.add_argument(
        "--fcd-output",
        default=None,
        help=(
            "Export SUMO FCD trajectories for external SSAM. If this is an .xml path, "
            "the script writes *_baseline.xml and *_risk_aware.xml; otherwise it is "
            "treated as a directory containing baseline.fcd.xml and risk_aware.fcd.xml."
        ),
    )
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args()

    route_file = args.route_file or _route_for_demand(args.demand)
    if not os.path.exists(route_file):
        raise FileNotFoundError(route_file)
    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(args.ckpt)

    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = args.out_dir or os.path.join(C.BASE_DIR, "outputs", f"risk_aware_sim_{args.demand}_{stamp}")
    os.makedirs(out_dir, exist_ok=True)
    baseline_fcd = _resolve_fcd_output(args.fcd_output, "baseline")
    risk_fcd = _resolve_fcd_output(args.fcd_output, "risk_aware")
    baseline_tripinfo = os.path.join(out_dir, "baseline.tripinfo.xml")
    risk_tripinfo = os.path.join(out_dir, "risk_aware.tripinfo.xml")

    risk_cfg = RiskConfig(
        hazard_multiplier=args.event_scale if args.event_scale is not None else args.hazard_multiplier,
        cooldown_s=args.cooldown_s,
        upstream_distance_m=args.upstream_distance_m,
        conflict_distance_m=args.conflict_distance_m,
        comfort_decel_mps2=args.comfort_decel_mps2,
        stop_buffer_m=args.stop_buffer_m,
        min_brake_speed_mps=args.min_brake_speed_mps,
        max_vehicles_per_event=args.max_vehicles_per_event,
        disruption_duration_s=args.disruption_duration_s,
    )

    report: Dict = {
        "demand": args.demand,
        "route_file": route_file,
        "ckpt": args.ckpt,
        "seed": args.seed,
        "num_seconds": args.num_seconds,
        "risk_config": asdict(risk_cfg),
        "common_random_field": "seed+time_step+crossing_id",
        "event_plan_in": os.path.abspath(args.event_plan_in) if args.event_plan_in else None,
        "ssam_note": "FCD trajectories are exported here; SSAM conflict counts are computed post-hoc.",
    }

    event_plan = read_event_plan(args.event_plan_in, delta_time=C.DELTA_TIME) if args.event_plan_in else None

    if not args.risk_only:
        report["baseline"] = run_policy_episode(
            ckpt_path=args.ckpt,
            route_file=route_file,
            seed=args.seed,
            risk_cfg=None,
            actor_key=args.actor_key,
            num_seconds=args.num_seconds,
            additional_sumo_cmd=merge_sumo_cmds(
                make_fcd_sumo_cmd(baseline_fcd) if baseline_fcd else None,
                make_tripinfo_sumo_cmd(baseline_tripinfo),
            ),
        )
        attach_tripinfo_metrics(report["baseline"], baseline_tripinfo, horizon_s=args.num_seconds)
        if baseline_fcd:
            report["baseline"]["fcd_output"] = baseline_fcd
            report["baseline"]["fcd_vehicle_count"] = parse_fcd_vehicle_count(baseline_fcd)

    risk = run_policy_episode(
        ckpt_path=args.ckpt,
        route_file=route_file,
        seed=args.seed,
        risk_cfg=risk_cfg,
        actor_key=args.actor_key,
        event_plan=event_plan,
        num_seconds=args.num_seconds,
        additional_sumo_cmd=merge_sumo_cmds(
            make_fcd_sumo_cmd(risk_fcd) if risk_fcd else None,
            make_tripinfo_sumo_cmd(risk_tripinfo),
        ),
    )
    events = list(risk.pop("_risk_events", []))
    attach_tripinfo_metrics(risk, risk_tripinfo, horizon_s=args.num_seconds)
    if risk_fcd:
        risk["fcd_output"] = risk_fcd
        risk["fcd_vehicle_count"] = parse_fcd_vehicle_count(risk_fcd)
    report["risk_aware"] = risk

    if "baseline" in report:
        base = report["baseline"]
        report["efficiency_loss"] = float(base.get("efficiency", 0.0)) - float(risk.get("efficiency", 0.0))
        report["travel_time_increase_s"] = (
            float(risk.get("total_travel_time_s", 0.0)) - float(base.get("total_travel_time_s", 0.0))
        )
        report["time_loss_increase_s"] = (
            float(risk.get("total_time_loss_s", 0.0)) - float(base.get("total_time_loss_s", 0.0))
        )
        report["vehicle_waiting_time_increase_s"] = (
            float(risk.get("total_vehicle_waiting_time_s", 0.0))
            - float(base.get("total_vehicle_waiting_time_s", 0.0))
        )
        report["throughput_drop_veh_per_hour"] = (
            float(base.get("throughput_veh_per_hour", 0.0)) - float(risk.get("throughput_veh_per_hour", 0.0))
        )
        report["completion_rate_departed_drop"] = (
            float(base.get("completion_rate_departed", 0.0)) - float(risk.get("completion_rate_departed", 0.0))
        )
        report["completion_rate_demand_drop"] = (
            float(base.get("completion_rate_demand", 0.0)) - float(risk.get("completion_rate_demand", 0.0))
        )
        report["unfinished_vehicle_demand_increase"] = (
            float(risk.get("unfinished_vehicle_demand", 0.0)) - float(base.get("unfinished_vehicle_demand", 0.0))
        )
        report["pending_vehicle_count_increase"] = (
            float(risk.get("pending_vehicle_count_end", 0.0)) - float(base.get("pending_vehicle_count_end", 0.0))
        )
        report["active_vehicle_count_increase"] = (
            float(risk.get("active_vehicle_count_end", 0.0)) - float(base.get("active_vehicle_count_end", 0.0))
        )
        report["queue_efficiency_loss"] = (
            float(base.get("queue_efficiency", 0.0)) - float(risk.get("queue_efficiency", 0.0))
        )
        report["waiting_time_increase"] = report["vehicle_waiting_time_increase_s"]
        report["ped_risk_change"] = float(risk.get("ped_risk", 0.0)) - float(base.get("ped_risk", 0.0))

    json_path = os.path.join(out_dir, "risk_aware_sim.json")
    events_path = os.path.join(out_dir, "risk_events.csv")
    write_event_csv(events, events_path)
    report["event_csv"] = events_path

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(_jsonable(report), f, indent=2, sort_keys=True)

    print(json.dumps(_jsonable(report), indent=2, sort_keys=True))
    print(f"[risk_aware_sim] json={json_path}")
    print(f"[risk_aware_sim] events={events_path}")


if __name__ == "__main__":
    main()
