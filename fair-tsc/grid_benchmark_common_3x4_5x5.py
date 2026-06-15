"""Launch helpers for 3x4/5x5 benchmark runs.

These helpers patch ``config`` at runtime so the original 4x4 training and
comparison files can be reused without editing them.
"""

from __future__ import annotations

import argparse
import csv
import json
import importlib
import os
import time
from typing import Dict, Iterable, List, Optional

import numpy as np


MAP_SPECS = {
    "3x4": {"grid_dir": "3x4grid", "prefix": "3x4", "num_agents": 12},
    "5x5": {"grid_dir": "5x5grid", "prefix": "5x5", "num_agents": 25},
}

GROUPS = {
    "1": ["fixed_time", "max_pressure"],
    "rule": ["fixed_time", "max_pressure"],
    "2": ["ma2c"],
    "local": ["ma2c"],
    "3": ["colight"],
    "graph": ["colight"],
    "all": ["fixed_time", "max_pressure", "ma2c", "colight"],
}

METHOD_MODULES = {
    "fixed_time": "baselines.fixed_time",
    "max_pressure": "baselines.max_pressure",
    "ma2c": "baselines.ma2c",
    "colight": "baselines.colight",
    "fairsignal": "baselines.fairsignal",
    "sociallight": "baselines.sociallight",
}


def repo_base_dir() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def map_paths(base_dir: str, map_name: str, demand: str) -> Dict[str, str]:
    spec = MAP_SPECS[map_name]
    grid_dir = os.path.join(base_dir, "nets", spec["grid_dir"])
    prefix = spec["prefix"]
    return {
        "grid_dir": grid_dir,
        "net_file": os.path.join(grid_dir, f"{prefix}.net.xml"),
        "route_file": os.path.join(grid_dir, f"{prefix}_{demand}.rou.xml"),
        "sumocfg_file": os.path.join(grid_dir, f"{prefix}_{demand}.sumocfg"),
    }


def set_env_defaults(args, fairness_enabled: Optional[bool] = None) -> None:
    base_dir = os.path.abspath(args.base_dir or repo_base_dir())
    paths = map_paths(base_dir, args.map_name, args.demand)
    os.environ["FAIR_TSC_BASE_DIR"] = base_dir
    os.environ["FAIR_TSC_NET_FILE"] = paths["net_file"]
    os.environ["FAIR_TSC_ROUTE_FILE"] = paths["route_file"]
    os.environ["FAIR_TSC_DEMAND"] = args.demand
    os.environ["FAIR_TSC_SEED"] = str(args.seed)
    os.environ["FAIR_TSC_ALPHA"] = str(args.fair_alpha)
    os.environ["FAIR_TSC_PED_REWARD_MODE"] = args.ped_reward_mode
    os.environ["FAIR_TSC_OMEGA_P"] = str(args.omega_p)
    os.environ["FAIR_TSC_TIME_TO_TELEPORT"] = str(args.time_to_teleport)
    if getattr(args, "num_seconds", None) is not None:
        os.environ["FAIR_TSC_NUM_SECONDS"] = str(args.num_seconds)
    if getattr(args, "total_steps", None) is not None:
        os.environ["FAIR_TSC_TOTAL_STEPS"] = str(args.total_steps)
    if getattr(args, "t_warm", None) is not None:
        os.environ["FAIR_TSC_T_WARM"] = str(args.t_warm)
    if getattr(args, "ue_ckpt", ""):
        os.environ["FAIR_TSC_UE_CKPT"] = os.path.abspath(os.path.expanduser(args.ue_ckpt))
    if getattr(args, "init_from_ue", False):
        os.environ["FAIR_TSC_INIT_MARL_FROM_UE_CKPT"] = "1"
    if fairness_enabled is not None:
        os.environ["FAIR_TSC_FAIRNESS_ENABLED"] = "1" if fairness_enabled else "0"


def configure_runtime(C, args, run_kind: str, fairness_enabled: Optional[bool] = None):
    base_dir = os.path.abspath(args.base_dir or repo_base_dir())
    paths = map_paths(base_dir, args.map_name, args.demand)
    missing = [path for path in (paths["net_file"], paths["route_file"]) if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError("Missing benchmark input(s): " + ", ".join(missing))

    stamp = time.strftime("%Y%m%d_%H%M")
    tag = f"_{args.run_tag.strip()}" if args.run_tag else ""
    if run_kind == "ue_reference":
        prefix = "ue_ref"
    elif run_kind == "policy_eval":
        prefix = f"eval_{getattr(args, 'method', 'policy')}"
    else:
        prefix = "fair_tsc" if fairness_enabled is not False else "mappo"
    run_name = f"{prefix}_{args.map_name}_{args.demand}_s{args.seed}{tag}_{stamp}"

    C.BASE_DIR = base_dir
    C.NET_FILE = paths["net_file"]
    C.ROUTE_FILE = paths["route_file"]
    C.DEMAND_LEVEL = args.demand
    C.SEED = int(args.seed)
    C.NUM_AGENTS = int(MAP_SPECS[args.map_name]["num_agents"])
    C.BATCH_SIZE = int(C.ROLLOUT_LENGTH) * int(C.NUM_AGENTS)
    C.FAIR_ALPHA = float(args.fair_alpha)
    C.PED_REWARD_MODE = args.ped_reward_mode
    C.OMEGA_P = float(args.omega_p)
    C.TIME_TO_TELEPORT = int(args.time_to_teleport)
    if getattr(args, "num_seconds", None) is not None:
        C.NUM_SECONDS = int(args.num_seconds)
        C.STEPS_PER_EPISODE = int(C.NUM_SECONDS) // int(C.DELTA_TIME)
        C.PHASE_UNSERVED_INTERVAL = int(C.NUM_SECONDS)
    if getattr(args, "total_steps", None) is not None:
        C.TOTAL_STEPS = int(args.total_steps)
    if getattr(args, "t_warm", None) is not None:
        C.T_WARM = int(args.t_warm)
    if getattr(args, "ue_ckpt", ""):
        C.UE_CKPT = os.path.abspath(os.path.expanduser(args.ue_ckpt))
    if getattr(args, "init_from_ue", False):
        C.INIT_MARL_FROM_UE_CKPT = True
    if fairness_enabled is not None:
        C.FAIRNESS_ENABLED = bool(fairness_enabled)
        C.RUN_PREFIX = "fair_tsc" if fairness_enabled else "mappo_calib"

    out_root = os.path.join(base_dir, "outputs", "final_output")
    ckpt_root = os.path.join(base_dir, "checkpoints", "grid_benchmarks", args.map_name)
    if run_kind == "comparison":
        run_name = f"grid_{args.map_name}_comparison_{args.group}_s{args.seed}{tag}_{stamp}"
        C.OUTPUT_DIR = os.path.abspath(args.out_dir) if getattr(args, "out_dir", "") else os.path.join(out_root, run_name)
        C.CKPT_DIR = ckpt_root
    else:
        C.RUN_NAME = run_name
        C.OUTPUT_DIR = os.path.abspath(args.out_dir) if getattr(args, "out_dir", "") else os.path.join(out_root, run_name)
        C.CKPT_DIR = os.path.abspath(args.ckpt_dir) if getattr(args, "ckpt_dir", "") else os.path.join(ckpt_root, run_name)
    return paths


def add_common_args(parser: argparse.ArgumentParser, default_map: str) -> None:
    parser.add_argument("--map-name", choices=sorted(MAP_SPECS), default=default_map)
    parser.add_argument("--demand", default="curriculum_lmhu")
    parser.add_argument("--seed", type=int, default=54)
    parser.add_argument("--base-dir", default="")
    parser.add_argument("--run-tag", default="")
    parser.add_argument("--num-seconds", type=int, default=None)
    parser.add_argument("--fair-alpha", type=float, default=0.7)
    parser.add_argument("--ped-reward-mode", choices=["queue", "wait", "queue_wait"], default="queue")
    parser.add_argument("--omega-p", type=float, default=1.0)
    parser.add_argument("--time-to-teleport", type=int, default=600)
    parser.add_argument("--ue-ckpt", default="")
    parser.add_argument("--init-from-ue", action="store_true")
    parser.add_argument("--dry-run", action="store_true")


def train_arg_parser(default_map: str, description: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=description)
    add_common_args(parser, default_map)
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--t-warm", type=int, default=None)
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--ckpt-dir", default="")
    return parser


def comparison_arg_parser(default_map: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run 3x4/5x5 benchmark comparison group.")
    add_common_args(parser, default_map)
    parser.add_argument("--group", default="all", choices=sorted(GROUPS))
    parser.add_argument("--methods", default="")
    parser.add_argument("--episodes", type=int, default=int(os.environ.get("FAIR_TSC_COMPARISON_EPISODES", "300")))
    parser.add_argument("--eval-episodes", type=int, default=int(os.environ.get("FAIR_TSC_COMPARISON_EVAL_EPISODES", "30")))
    parser.add_argument("--last-n", type=int, default=int(os.environ.get("FAIR_TSC_COMPARISON_LAST_N", "30")))
    parser.add_argument("--total-steps", type=int, default=None)
    parser.add_argument("--t-warm", type=int, default=None)
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--ckpt-dir", default="")
    return parser


def print_runtime_summary(C, args, paths: Dict[str, str], run_kind: str) -> None:
    print("===== grid benchmark runtime =====")
    print(f"kind={run_kind} map={args.map_name} demand={args.demand} seed={args.seed}")
    print(f"net={C.NET_FILE}")
    print(f"route={C.ROUTE_FILE}")
    print(f"sumocfg={paths['sumocfg_file']}")
    print(f"num_seconds={C.NUM_SECONDS} delta={C.DELTA_TIME} teleport={C.TIME_TO_TELEPORT}")
    print(f"alpha={C.FAIR_ALPHA} ped_mode={C.PED_REWARD_MODE} omega_p={C.OMEGA_P}")
    print(f"output={C.OUTPUT_DIR}")
    print(f"ckpt={C.CKPT_DIR}")
    if getattr(C, "UE_CKPT", ""):
        print(f"ue_ckpt={C.UE_CKPT}")


def dry_run_env(C) -> None:
    from sumo_env import FairTSCEnv

    env = FairTSCEnv(
        net_file=C.NET_FILE,
        route_file=C.ROUTE_FILE,
        out_csv_name=None,
        num_seconds=min(int(C.NUM_SECONDS), 20),
        delta_time=C.DELTA_TIME,
        min_green=C.MIN_GREEN,
    )
    try:
        obs = env.reset(seed=C.SEED)
        print(
            f"[dry-run] agents={env.num_agents} local_obs={env.local_obs_dim} "
            f"global_obs={env.global_obs_dim} action_dim={env.action_dim} obs={len(obs)}"
        )
    finally:
        env.close()


def run_training(default_map: str, fairness_enabled: bool, description: str) -> None:
    parser = train_arg_parser(default_map, description)
    args = parser.parse_args()
    set_env_defaults(args, fairness_enabled=fairness_enabled)
    import config as C

    paths = configure_runtime(C, args, run_kind="train", fairness_enabled=fairness_enabled)
    print_runtime_summary(C, args, paths, "fair_tsc" if fairness_enabled else "mappo")
    if args.dry_run:
        dry_run_env(C)
        return

    import train_fair_tsc_cox_merged as trainer

    trainer.main()


def _mean(seq) -> float:
    arr = np.asarray(list(seq), dtype=np.float64)
    return float(arr.mean()) if arr.size else 0.0


def _save_ue_ckpt(path: str, actor, critic, env, episode: int, global_step: int, C) -> None:
    import torch

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = {
        "episode": int(episode),
        "global_step": int(global_step),
        "baseline": "ue_reference_ippo",
        "fairness_enabled": False,
        "demand": C.DEMAND_LEVEL,
        "seed": C.SEED,
        "actor_ue": actor.state_dict(),
        "critic_ue": critic.state_dict(),
        "actor_ippo": actor.state_dict(),
        "critic_ippo": critic.state_dict(),
        "actor_marl": actor.state_dict(),
        "critic_marl": critic.state_dict(),
        "local_obs_dim": env.local_obs_dim,
        "global_obs_dim": env.global_obs_dim,
        "num_agents": env.num_agents,
        "action_dim": env.action_dim,
        "actor_hidden": C.ACTOR_HIDDEN,
        "critic_hidden": C.CRITIC_HIDDEN,
    }
    torch.save(payload, path)


def run_ue_reference(default_map: str, description: str) -> None:
    """Train a same-map IPPO/UE reference checkpoint for Fair-TSC metrics."""
    parser = train_arg_parser(default_map, description)
    args = parser.parse_args()
    set_env_defaults(args, fairness_enabled=False)
    import config as C

    paths = configure_runtime(C, args, run_kind="ue_reference", fairness_enabled=False)
    if args.total_steps is None:
        C.TOTAL_STEPS = int(C.T_WARM)
    print_runtime_summary(C, args, paths, "ue_reference")
    print(f"target_steps={C.TOTAL_STEPS}")
    if args.dry_run:
        dry_run_env(C)
        return

    import torch
    from baselines.ippo import collect_episode_with_metrics
    from evaluate import MetricsCollector
    from networks import SharedActor, SharedCritic
    from ppo_core import ppo_update
    from rollout_buffer import RolloutBuffer
    from sumo_env import FairTSCEnv

    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(C.OUTPUT_DIR, exist_ok=True)
    os.makedirs(C.CKPT_DIR, exist_ok=True)
    log_path = os.path.join(C.OUTPUT_DIR, "train_log.csv")

    env = FairTSCEnv(
        net_file=C.NET_FILE,
        route_file=C.ROUTE_FILE,
        out_csv_name=None,
        num_seconds=C.NUM_SECONDS,
        delta_time=C.DELTA_TIME,
        min_green=C.MIN_GREEN,
    )
    log_file = None
    try:
        env.reset(seed=C.SEED)
        actor = SharedActor(env.local_obs_dim, env.num_agents, env.action_dim, C.ACTOR_HIDDEN).to(device)
        critic = SharedCritic(env.global_obs_dim, env.num_agents, C.CRITIC_HIDDEN).to(device)
        actor_optim = torch.optim.Adam(actor.parameters(), lr=C.ACTOR_LR)
        critic_optim = torch.optim.Adam(critic.parameters(), lr=C.CRITIC_LR)

        log_fields = [
            "stage",
            "episode",
            "global_step",
            "wall_time_s",
            "fairness_enabled",
            "credit_mode",
            "reward_mean",
            "reward_min",
            "reward_max",
            "reward_vehicle_component",
            "reward_ped_component",
            "reward_env_component_sum",
            "vehicle_queue_mean",
            "ped_queue_mean",
            "theil_intra",
            "max_phase_interval",
            "system_wait_mean",
            "ped_wait",
            "ped_risk",
            "time_to_teleport",
            "teleported_total",
            "departed_total",
            "arrived_total",
            "completion_rate_departed",
            "completion_rate_demand",
            "unfinished_vehicle_demand",
            "policy_loss",
            "value_loss",
            "entropy",
            "approx_kl",
            "clip_frac",
            "explained_var",
        ]
        log_file = open(log_path, "w", newline="", encoding="utf-8")
        writer = csv.DictWriter(log_file, fieldnames=log_fields, extrasaction="ignore")
        writer.writeheader()

        print(f"[UE reference] run={C.RUN_NAME}")
        print(f"[UE reference] log={log_path}")
        t0 = time.time()
        episode = 0
        global_step = 0
        while global_step < C.TOTAL_STEPS:
            episode += 1
            buffer = RolloutBuffer(env.agent_ids, env.num_agents)
            coll = MetricsCollector()
            ep_reward, n_steps = collect_episode_with_metrics(
                env,
                actor,
                critic,
                buffer,
                device,
                seed=C.SEED + episode,
                coll=coll,
            )
            global_step += n_steps
            stats = ppo_update(
                actor=actor,
                critic=critic,
                actor_optim=actor_optim,
                critic_optim=critic_optim,
                buffer=buffer,
                ppo_epochs=C.PPO_EPOCHS,
                minibatch_size=C.MINIBATCH_SIZE,
                clip_eps=C.CLIP_EPS,
                entropy_coeff=C.ENTROPY_COEFF,
                vf_coeff=C.VF_COEFF,
                grad_clip=C.GRAD_CLIP,
            )

            rewards = np.asarray(list(ep_reward.values()), dtype=np.float64)
            env_metrics = coll.finalize(env)
            vehicle_queue_series = env_metrics.get("agents_total_stopped_series", [])
            ped_queue_series = env_metrics.get("agents_total_ped_queued_series", [])
            denom = max(float(env.num_agents) * float(C.REWARD_SCALE), 1e-9)
            reward_vehicle_component = -float(np.sum(vehicle_queue_series)) / denom
            reward_ped_component = -float(C.OMEGA_P) * float(np.sum(ped_queue_series)) / denom
            completion_rate_departed = (
                float(env_metrics.get("arrived_total", 0.0) or 0.0)
                / max(float(env_metrics.get("departed_total", 0.0) or 0.0), 1.0)
            )
            elapsed = time.time() - t0
            row = {
                "stage": 1,
                "episode": episode,
                "global_step": global_step,
                "wall_time_s": elapsed,
                "fairness_enabled": 0,
                "credit_mode": "ue_reference_ippo",
                "reward_mean": float(rewards.mean()),
                "reward_min": float(rewards.min()),
                "reward_max": float(rewards.max()),
                "reward_vehicle_component": reward_vehicle_component,
                "reward_ped_component": reward_ped_component,
                "reward_env_component_sum": reward_vehicle_component + reward_ped_component,
                "vehicle_queue_mean": _mean(vehicle_queue_series),
                "ped_queue_mean": _mean(ped_queue_series),
                "theil_intra": float(env_metrics.get("theil_intra", 0.0) or 0.0),
                "max_phase_interval": float(env_metrics.get("max_phase_interval", 0.0) or 0.0),
                "system_wait_mean": _mean(env_metrics.get("system_total_waiting_time_series", [])),
                "ped_wait": _mean(env_metrics.get("agents_total_ped_waiting_time_series", [])),
                "ped_risk": float(env_metrics.get("ped_risk", 0.0) or 0.0),
                "time_to_teleport": float(C.TIME_TO_TELEPORT),
                "teleported_total": float(env_metrics.get("teleported_total", 0.0) or 0.0),
                "departed_total": float(env_metrics.get("departed_total", 0.0) or 0.0),
                "arrived_total": float(env_metrics.get("arrived_total", 0.0) or 0.0),
                "completion_rate_departed": completion_rate_departed,
                "completion_rate_demand": float(env_metrics.get("completion_rate_demand", 0.0) or 0.0),
                "unfinished_vehicle_demand": float(env_metrics.get("unfinished_vehicle_demand", 0.0) or 0.0),
                **stats,
            }
            writer.writerow(row)
            log_file.flush()

            print(
                f"[UE] ep={episode:4d} step={global_step:6d}/{C.TOTAL_STEPS} "
                f"R={rewards.mean():+.1f} Tintra={row['theil_intra']:.4f} "
                f"tel={row['teleported_total']:.0f} t={elapsed:.0f}s"
            )

            if episode % C.SAVE_CKPT_EVERY_N == 0:
                ckpt_path = os.path.join(C.CKPT_DIR, f"ep_{episode:04d}.pt")
                _save_ue_ckpt(ckpt_path, actor, critic, env, episode, global_step, C)
                print(f"   [ckpt] saved {ckpt_path}")

        final_path = os.path.join(C.CKPT_DIR, "final.pt")
        _save_ue_ckpt(final_path, actor, critic, env, episode, global_step, C)
        summary_path = os.path.join(C.OUTPUT_DIR, "ue_reference_summary.json")
        with open(summary_path, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "run_name": C.RUN_NAME,
                    "map_name": args.map_name,
                    "demand": C.DEMAND_LEVEL,
                    "seed": C.SEED,
                    "total_steps": int(C.TOTAL_STEPS),
                    "num_seconds": int(C.NUM_SECONDS),
                    "net_file": C.NET_FILE,
                    "route_file": C.ROUTE_FILE,
                    "final_ckpt": final_path,
                    "train_log": log_path,
                },
                handle,
                indent=2,
                sort_keys=True,
            )
        print(f"[done] {episode} episodes, {global_step} steps, {(time.time() - t0) / 60:.1f} min.")
        print(f"Final UE ckpt: {final_path}")
        print(f"Summary: {summary_path}")
    finally:
        try:
            if log_file is not None:
                log_file.close()
        except Exception:
            pass
        env.close()


def _jsonable_value(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return ""
    return value


def _jsonable_obj(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable_obj(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list):
        return [_jsonable_obj(v) for v in obj]
    if isinstance(obj, tuple):
        return [_jsonable_obj(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    return obj


def _write_csv(path: str, rows: List[Dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row.keys():
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _jsonable_value(v) for k, v in row.items()})


def _mean_result(results: Iterable[Dict]) -> Dict:
    results = list(results)
    if not results:
        return {}
    out: Dict = {}
    keys = sorted({k for r in results for k in r if not str(k).startswith("_")})
    for key in keys:
        vals = []
        for row in results:
            try:
                vals.append(float(row[key]))
            except (KeyError, TypeError, ValueError):
                pass
        if vals:
            out[key] = float(np.mean(vals))
            out[f"{key}_std"] = float(np.std(vals))
        elif key in results[-1]:
            out[key] = results[-1][key]
    return out


def _train_last_n_summary(artifact_dir: str, method: str, last_n: int) -> Dict:
    path = os.path.join(artifact_dir, f"{method}_train_log.csv")
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        return {}
    tail = rows[-int(last_n):]

    def mean_col(name: str) -> float:
        vals = []
        for row in tail:
            try:
                vals.append(float(row.get(name, "")))
            except ValueError:
                pass
        return float(np.mean(vals)) if vals else 0.0

    return {
        "train_last_n": int(len(tail)),
        "train_last_reward_mean": mean_col("reward_mean"),
        "train_last_reward_std_mean": mean_col("reward_std"),
        "train_last_theil_intra": mean_col("theil_intra"),
        "train_last_max_phase_interval": mean_col("max_phase_interval"),
    }


def find_latest_fair_tsc_ckpt(C, map_name: str, demand: str) -> str:
    import glob

    patterns = [
        os.path.join(C.BASE_DIR, "checkpoints", "grid_benchmarks", map_name, f"ue_ref_{map_name}_{demand}_*", "final.pt"),
        os.path.join(C.BASE_DIR, "checkpoints", "grid_benchmarks", map_name, f"ue_ref_{map_name}_*", "final.pt"),
        os.path.join(C.BASE_DIR, "checkpoints", "grid_benchmarks", map_name, f"fair_tsc_{map_name}_{demand}_*", "final.pt"),
        os.path.join(C.BASE_DIR, "checkpoints", "grid_benchmarks", map_name, f"fair_tsc_{map_name}_*", "final.pt"),
    ]
    candidates = []
    for pattern in patterns:
        candidates.extend(glob.glob(pattern))
    candidates = [path for path in candidates if os.path.exists(path)]
    if not candidates:
        raise FileNotFoundError(
            "No same-map UE reference/Fair-TSC checkpoint found. Run train_ue_reference first "
            "or pass --ue-ckpt explicitly."
        )
    return sorted(candidates, key=os.path.getmtime)[-1]


def _load_v_ue(C):
    from evaluate_3x4_5x5 import load_shared_ue_critic
    from sumo_env import FairTSCEnv

    if not C.UE_CKPT:
        raise ValueError("Comparison requires C.UE_CKPT.")
    env = FairTSCEnv(
        net_file=C.NET_FILE,
        route_file=C.ROUTE_FILE,
        out_csv_name=None,
        num_seconds=C.NUM_SECONDS,
        delta_time=C.DELTA_TIME,
        min_green=C.MIN_GREEN,
    )
    try:
        return load_shared_ue_critic(ckpt_path=C.UE_CKPT, env=env)
    finally:
        env.close()


def _run_rule_method(C, method: str, v_ue, out_dir: str, group: str, seed: int, eval_episodes: int) -> Dict:
    from comparison_artifacts import enrich_result, write_last_n_green_split_summary
    from evaluate_3x4_5x5 import attach_tripinfo_metrics, make_tripinfo_sumo_cmd

    module = importlib.import_module(METHOD_MODULES[method])
    results = []
    artifact_dir = os.path.join(out_dir, method)
    os.makedirs(artifact_dir, exist_ok=True)
    for ep in range(1, eval_episodes + 1):
        tripinfo = os.path.join(artifact_dir, f"tripinfo_eval_ep{ep:03d}.xml")
        result = module.main(
            v_ue=v_ue,
            additional_sumo_cmd=make_tripinfo_sumo_cmd(tripinfo),
            artifact_dir=artifact_dir,
            episode=ep,
            stage="eval",
            seed=seed + ep - 1,
        )
        result["route_file"] = C.ROUTE_FILE
        result = attach_tripinfo_metrics(result, tripinfo, horizon_s=C.NUM_SECONDS)
        results.append(result)
    result = _mean_result(results)
    result["eval_episodes"] = int(eval_episodes)
    result["green_split_last_n_csv"] = write_last_n_green_split_summary(
        artifact_dir, method, last_n=eval_episodes, stage="eval"
    )
    return enrich_result(result, method=method, group=group, seed=seed, episodes=0, artifact_dir=artifact_dir)


def _run_learned_method(C, method: str, v_ue, out_dir: str, group: str, seed: int, episodes: int, last_n: int) -> Dict:
    from comparison_artifacts import enrich_result, write_last_n_green_split_summary
    from evaluate_3x4_5x5 import attach_tripinfo_metrics, make_tripinfo_sumo_cmd

    module = importlib.import_module(METHOD_MODULES[method])
    artifact_dir = os.path.join(out_dir, method)
    os.makedirs(artifact_dir, exist_ok=True)
    tripinfo = os.path.join(artifact_dir, "tripinfo_final_eval.xml")
    result = module.main(
        v_ue=v_ue,
        additional_sumo_cmd=make_tripinfo_sumo_cmd(tripinfo),
        artifact_dir=artifact_dir,
        num_episodes=episodes,
        seed=seed,
    )
    result["route_file"] = C.ROUTE_FILE
    result = attach_tripinfo_metrics(result, tripinfo, horizon_s=C.NUM_SECONDS)
    result.update(_train_last_n_summary(artifact_dir, method, last_n=last_n))
    result["green_split_last_n_csv"] = write_last_n_green_split_summary(
        artifact_dir, method, last_n=last_n, stage="train"
    )
    return enrich_result(result, method=method, group=group, seed=seed, episodes=episodes, artifact_dir=artifact_dir)


def run_comparison(default_map: str) -> None:
    parser = comparison_arg_parser(default_map)
    args = parser.parse_args()
    set_env_defaults(args, fairness_enabled=None)
    import config as C

    paths = configure_runtime(C, args, run_kind="comparison", fairness_enabled=None)
    print_runtime_summary(C, args, paths, "comparison")

    methods = [m.strip() for m in args.methods.split(",") if m.strip()] or GROUPS[args.group]
    unknown = [m for m in methods if m not in METHOD_MODULES]
    if unknown:
        raise ValueError(f"Unknown methods: {unknown}")
    print(f"methods={methods} episodes={args.episodes} eval_episodes={args.eval_episodes}")

    if args.dry_run:
        dry_run_env(C)
        return

    if not C.UE_CKPT:
        C.UE_CKPT = find_latest_fair_tsc_ckpt(C, args.map_name, args.demand)
        print(f"ue_ckpt={C.UE_CKPT}")

    print("===== loading shared UE reference =====")
    v_ue = _load_v_ue(C)
    rows = []
    for method in methods:
        print(f"\n===== {method} =====")
        if method in {"fixed_time", "max_pressure"}:
            result = _run_rule_method(C, method, v_ue, C.OUTPUT_DIR, args.group, args.seed, args.eval_episodes)
        else:
            result = _run_learned_method(C, method, v_ue, C.OUTPUT_DIR, args.group, args.seed, args.episodes, args.last_n)
        rows.append(result)
        print(
            f"[{method}] eff={result.get('efficiency')} "
            f"equalTT={result.get('total_travel_time_equal_weight_s')} "
            f"eqCR={result.get('completion_rate_equal_weight_demand')} "
            f"Tinter={result.get('theil_inter')} Tintra={result.get('theil_intra')}"
        )

    summary_path = os.path.join(C.OUTPUT_DIR, "comparison_group_summary.csv")
    _write_csv(summary_path, rows)
    print(f"\n[grid comparison] wrote {summary_path}")


def policy_eval_arg_parser(default_map: str) -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate one Fair-TSC/MAPPO checkpoint on 3x4/5x5.")
    add_common_args(parser, default_map)
    parser.add_argument("--ckpt", default="", help="Checkpoint containing the policy actor.")
    parser.add_argument("--method", default="fair_tsc", help="Label used in output summaries.")
    parser.add_argument("--actor-key", default="actor_marl")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--save-plots", action="store_true")
    return parser


def run_policy_eval(default_map: str) -> None:
    parser = policy_eval_arg_parser(default_map)
    args = parser.parse_args()
    set_env_defaults(args, fairness_enabled=None)
    import config as C

    paths = configure_runtime(C, args, run_kind="policy_eval", fairness_enabled=None)
    print_runtime_summary(C, args, paths, "policy_eval")
    if args.dry_run:
        dry_run_env(C)
        return
    if not args.ckpt:
        raise ValueError("--ckpt is required unless --dry-run is used.")
    args.ckpt = os.path.abspath(os.path.expanduser(args.ckpt))
    if not os.path.exists(args.ckpt):
        raise FileNotFoundError(args.ckpt)
    if not C.UE_CKPT:
        C.UE_CKPT = args.ckpt

    import torch
    from comparison_artifacts import enrich_result
    from evaluate_3x4_5x5 import (
        attach_tripinfo_metrics,
        compute_deltas_from_rollout,
        load_shared_ue_critic,
        make_tripinfo_sumo_cmd,
    )
    from evaluate import MetricsCollector, evaluate_run
    from green_split_eval import green_split_from_phase_starts, write_csv
    from risk_aware_sim import _load_actor
    from sumo_env import FairTSCEnv

    os.makedirs(C.OUTPUT_DIR, exist_ok=True)
    tripinfo_path = os.path.join(C.OUTPUT_DIR, "tripinfo_policy_eval.xml")
    env = FairTSCEnv(
        net_file=C.NET_FILE,
        route_file=C.ROUTE_FILE,
        out_csv_name=None,
        num_seconds=C.NUM_SECONDS,
        delta_time=C.DELTA_TIME,
        min_green=C.MIN_GREEN,
        additional_sumo_cmd=make_tripinfo_sumo_cmd(tripinfo_path),
    )
    try:
        obs = env.reset(seed=C.SEED)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        actor = _load_actor(env, args.ckpt, actor_key=args.actor_key, device=device)
        v_ue = load_shared_ue_critic(ckpt_path=C.UE_CKPT, env=env, device=device)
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
            rewards_array = np.array([reward[a] for a in env.agent_ids], dtype=np.float32)
            coll.add(info, mean_reward=float(rewards_array.mean()) if rewards_array.size else 0.0)
            rollout.append({"global_obs": global_obs, "rewards_array": rewards_array})
            obs = next_obs

        phase_log = env.get_phase_start_log()
        env_metrics = coll.finalize(env)
    finally:
        env.close()

    per_agent_rows, network_rows = green_split_from_phase_starts(phase_log, horizon_s=C.NUM_SECONDS)
    per_agent_csv = os.path.join(C.OUTPUT_DIR, "green_split_by_intersection.csv")
    network_csv = os.path.join(C.OUTPUT_DIR, "green_split_network.csv")
    write_csv(per_agent_csv, per_agent_rows)
    write_csv(network_csv, network_rows)
    plot_paths = {}
    if args.save_plots:
        from green_split_eval import save_plots

        plot_paths = save_plots(C.OUTPUT_DIR, per_agent_rows, network_rows)

    if rollout:
        deltas = compute_deltas_from_rollout(rollout, v_ue=v_ue, num_agents=len(env.agent_ids), gamma=C.GAMMA)
    else:
        deltas = np.zeros((1, int(MAP_SPECS[args.map_name]["num_agents"])), dtype=np.float32)
    result = evaluate_run(deltas, env_metrics, delta_valid=True)
    result["route_file"] = C.ROUTE_FILE
    result = attach_tripinfo_metrics(result, tripinfo_path, horizon_s=C.NUM_SECONDS)
    result = enrich_result(
        result,
        method=args.method,
        group="checkpoint_eval",
        seed=args.seed,
        episodes=1,
        artifact_dir=C.OUTPUT_DIR,
    )
    result.update(
        {
            "ckpt": args.ckpt,
            "actor_key": args.actor_key,
            "ue_ckpt": C.UE_CKPT,
            "green_split_by_intersection_csv": per_agent_csv,
            "green_split_network_csv": network_csv,
            "plots": plot_paths,
            "network_green_split": network_rows,
        }
    )

    summary_csv = os.path.join(C.OUTPUT_DIR, "policy_eval_summary.csv")
    summary_json = os.path.join(C.OUTPUT_DIR, "policy_eval_summary.json")
    _write_csv(summary_csv, [result])
    with open(summary_json, "w", encoding="utf-8") as handle:
        json.dump(_jsonable_obj(result), handle, indent=2, sort_keys=True)
    print(json.dumps(_jsonable_obj(result), indent=2, sort_keys=True))
    print(f"[policy eval] csv={summary_csv}")
    print(f"[policy eval] json={summary_json}")
