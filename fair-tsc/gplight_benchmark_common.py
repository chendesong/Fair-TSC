"""Standalone GPLight runners for 4x4/3x4/5x5 benchmarks."""

from __future__ import annotations

import argparse
import csv
import glob
import importlib
import os
import time
from typing import Dict, List, Optional

import numpy as np


MAP_SPECS = {
    "4x4": {
        "grid_dir": "4x4grid",
        "prefix": "4x4",
        "num_agents": 16,
        "default_demand": "curriculum_lmhu_ped",
        "net_file": "4x4_ped_yellow.net.xml",
        "default_groups": 4,
    },
    "3x4": {
        "grid_dir": "3x4grid",
        "prefix": "3x4",
        "num_agents": 12,
        "default_demand": "curriculum_lmhu",
        "net_file": "3x4.net.xml",
        "default_groups": 3,
    },
    "5x5": {
        "grid_dir": "5x5grid",
        "prefix": "5x5",
        "num_agents": 25,
        "default_demand": "curriculum_lmhu",
        "net_file": "5x5.net.xml",
        "default_groups": 5,
    },
}


def repo_base_dir() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def map_paths(base_dir: str, map_name: str, demand: str) -> Dict[str, str]:
    spec = MAP_SPECS[map_name]
    grid_dir = os.path.join(base_dir, "nets", spec["grid_dir"])
    prefix = spec["prefix"]
    return {
        "grid_dir": grid_dir,
        "net_file": os.path.join(grid_dir, spec["net_file"]),
        "route_file": os.path.join(grid_dir, f"{prefix}_{demand}.rou.xml"),
        "sumocfg_file": os.path.join(grid_dir, f"{prefix}_{demand}.sumocfg"),
    }


def _jsonable_value(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, np.ndarray):
        return ""
    return value


def _write_csv(path: str, rows: List[Dict]) -> None:
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    if not rows:
        return
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: _jsonable_value(v) for k, v in row.items()})


def _train_last_n_summary(artifact_dir: str, last_n: int) -> Dict:
    path = os.path.join(artifact_dir, "gplight_train_log.csv")
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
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


def find_latest_ue_ckpt(base_dir: str, map_name: str, demand: str, seed: int) -> str:
    patterns = []
    if map_name in {"3x4", "5x5"}:
        root = os.path.join(base_dir, "checkpoints", "grid_benchmarks", map_name)
        patterns.extend(
            [
                os.path.join(root, f"ue_ref_{map_name}_{demand}_s{seed}_*", "final.pt"),
                os.path.join(root, f"ue_ref_{map_name}_*", "final.pt"),
                os.path.join(root, f"fair_tsc_{map_name}_{demand}_s{seed}_*", "final.pt"),
                os.path.join(root, f"fair_tsc_{map_name}_*", "final.pt"),
            ]
        )
    else:
        root = os.path.join(base_dir, "checkpoints")
        patterns.extend(
            [
                os.path.join(root, f"ue_ref_4x4_{demand}_s{seed}_*", "final.pt"),
                os.path.join(root, f"ippo_4x4_{demand}_s{seed}_*", "final.pt"),
                os.path.join(root, f"fair_tsc_4x4_{demand}_s{seed}_*", "final.pt"),
                os.path.join(root, f"mappo*_4x4_{demand}_s{seed}_*", "final.pt"),
                os.path.join(root, "ue_ref_4x4_*", "final.pt"),
                os.path.join(root, "ippo_4x4_*", "final.pt"),
                os.path.join(root, "fair_tsc_4x4_*", "final.pt"),
                os.path.join(root, "mappo*_4x4_*", "final.pt"),
            ]
        )

    hits: List[str] = []
    for pattern in patterns:
        hits.extend(glob.glob(pattern))
    hits = [h for h in hits if os.path.exists(h)]
    if not hits:
        raise FileNotFoundError(
            "No UE-compatible checkpoint found. Pass --ue-ckpt explicitly. "
            f"map={map_name} demand={demand} seed={seed}"
        )
    return max(hits, key=os.path.getmtime)


def build_parser(default_map: str) -> argparse.ArgumentParser:
    spec = MAP_SPECS[default_map]
    parser = argparse.ArgumentParser(description=f"Run GPLight on the {default_map} benchmark.")
    parser.add_argument("--map-name", choices=sorted(MAP_SPECS), default=default_map)
    parser.add_argument("--demand", default=spec["default_demand"])
    parser.add_argument("--seed", type=int, default=54)
    parser.add_argument("--episodes", type=int, default=int(os.environ.get("FAIR_TSC_COMPARISON_EPISODES", "300")))
    parser.add_argument("--last-n", type=int, default=int(os.environ.get("FAIR_TSC_COMPARISON_LAST_N", "30")))
    parser.add_argument("--base-dir", default="")
    parser.add_argument("--run-tag", default="final")
    parser.add_argument("--num-seconds", type=int, default=None)
    parser.add_argument("--groups", type=int, default=0)
    parser.add_argument("--fair-alpha", type=float, default=0.7)
    parser.add_argument("--ped-reward-mode", choices=["queue", "wait", "queue_wait"], default="queue")
    parser.add_argument("--omega-p", type=float, default=1.0)
    parser.add_argument("--time-to-teleport", type=int, default=600)
    parser.add_argument("--ue-ckpt", default="")
    parser.add_argument("--out-dir", default="")
    parser.add_argument("--dry-run", action="store_true")
    return parser


def configure_runtime(C, args) -> Dict[str, str]:
    base_dir = os.path.abspath(args.base_dir or repo_base_dir())
    paths = map_paths(base_dir, args.map_name, args.demand)
    missing = [path for path in (paths["net_file"], paths["route_file"]) if not os.path.exists(path)]
    if missing:
        raise FileNotFoundError("Missing GPLight input(s): " + ", ".join(missing))

    spec = MAP_SPECS[args.map_name]
    groups = int(args.groups) if int(args.groups) > 0 else int(spec["default_groups"])
    os.environ["FAIR_TSC_BASE_DIR"] = base_dir
    os.environ["FAIR_TSC_NET_FILE"] = paths["net_file"]
    os.environ["FAIR_TSC_ROUTE_FILE"] = paths["route_file"]
    os.environ["FAIR_TSC_DEMAND"] = args.demand
    os.environ["FAIR_TSC_SEED"] = str(args.seed)
    os.environ["FAIR_TSC_FAIRNESS_ENABLED"] = "0"
    os.environ["FAIR_TSC_ALPHA"] = str(args.fair_alpha)
    os.environ["FAIR_TSC_PED_REWARD_MODE"] = args.ped_reward_mode
    os.environ["FAIR_TSC_OMEGA_P"] = str(args.omega_p)
    os.environ["FAIR_TSC_TIME_TO_TELEPORT"] = str(args.time_to_teleport)
    os.environ["FAIR_TSC_GPLIGHT_GROUPS"] = str(groups)
    if args.num_seconds is not None:
        os.environ["FAIR_TSC_NUM_SECONDS"] = str(args.num_seconds)

    C.BASE_DIR = base_dir
    C.NET_FILE = paths["net_file"]
    C.ROUTE_FILE = paths["route_file"]
    C.DEMAND_LEVEL = args.demand
    C.SEED = int(args.seed)
    C.NUM_AGENTS = int(spec["num_agents"])
    C.BATCH_SIZE = int(C.ROLLOUT_LENGTH) * int(C.NUM_AGENTS)
    C.FAIRNESS_ENABLED = False
    C.FAIR_ALPHA = float(args.fair_alpha)
    C.PED_REWARD_MODE = args.ped_reward_mode
    C.OMEGA_P = float(args.omega_p)
    C.TIME_TO_TELEPORT = int(args.time_to_teleport)
    if args.num_seconds is not None:
        C.NUM_SECONDS = int(args.num_seconds)
        C.STEPS_PER_EPISODE = int(C.NUM_SECONDS) // int(C.DELTA_TIME)
        C.PHASE_UNSERVED_INTERVAL = int(C.NUM_SECONDS)

    if args.ue_ckpt:
        C.UE_CKPT = os.path.abspath(os.path.expanduser(args.ue_ckpt))
    elif args.dry_run:
        C.UE_CKPT = ""
    else:
        C.UE_CKPT = find_latest_ue_ckpt(base_dir, args.map_name, args.demand, int(args.seed))
    if C.UE_CKPT:
        os.environ["FAIR_TSC_UE_CKPT"] = C.UE_CKPT

    stamp = time.strftime("%Y%m%d_%H%M")
    tag = f"_{args.run_tag.strip()}" if args.run_tag else ""
    run_name = f"gplight_{args.map_name}_{args.demand}_s{args.seed}{tag}_{stamp}"
    out_root = os.path.join(base_dir, "outputs", "final_output")
    C.OUTPUT_DIR = os.path.abspath(args.out_dir) if args.out_dir else os.path.join(out_root, run_name)
    C.CKPT_DIR = os.path.join(base_dir, "checkpoints", "grid_benchmarks", args.map_name, run_name)
    os.makedirs(C.OUTPUT_DIR, exist_ok=True)
    return paths


def print_runtime_summary(C, args, paths: Dict[str, str]) -> None:
    print("===== GPLight benchmark runtime =====")
    print(f"map={args.map_name} demand={args.demand} seed={args.seed} episodes={args.episodes}")
    print(f"net={C.NET_FILE}")
    print(f"route={C.ROUTE_FILE}")
    print(f"sumocfg={paths['sumocfg_file']}")
    print(f"num_seconds={C.NUM_SECONDS} delta={C.DELTA_TIME} teleport={C.TIME_TO_TELEPORT}")
    print(f"groups={os.environ.get('FAIR_TSC_GPLIGHT_GROUPS')}")
    print(f"ped_mode={C.PED_REWARD_MODE} omega_p={C.OMEGA_P}")
    print(f"ue_ckpt={C.UE_CKPT or '<dry-run unresolved>'}")
    print(f"output={C.OUTPUT_DIR}")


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


def _load_v_ue(C):
    from evaluate import load_shared_ue_critic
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
        env.reset(seed=C.SEED)
        return load_shared_ue_critic(ckpt_path=C.UE_CKPT, env=env)
    finally:
        env.close()


def run_gplight(default_map: str) -> None:
    parser = build_parser(default_map)
    args = parser.parse_args()
    import config as C

    paths = configure_runtime(C, args)
    print_runtime_summary(C, args, paths)
    if args.dry_run:
        dry_run_env(C)
        return

    from comparison_artifacts import enrich_result, write_last_n_green_split_summary
    from evaluate_3x4_5x5 import attach_tripinfo_metrics, make_tripinfo_sumo_cmd

    v_ue = _load_v_ue(C)
    module = importlib.import_module("baselines.gplight")
    artifact_dir = os.path.join(C.OUTPUT_DIR, "gplight")
    os.makedirs(artifact_dir, exist_ok=True)
    tripinfo = os.path.join(artifact_dir, "tripinfo_final_eval.xml")
    result = module.main(
        v_ue=v_ue,
        additional_sumo_cmd=make_tripinfo_sumo_cmd(tripinfo),
        artifact_dir=artifact_dir,
        num_episodes=args.episodes,
        seed=args.seed,
    )
    result["route_file"] = C.ROUTE_FILE
    result = attach_tripinfo_metrics(result, tripinfo, horizon_s=C.NUM_SECONDS)
    result.update(_train_last_n_summary(artifact_dir, args.last_n))
    result["green_split_last_n_csv"] = write_last_n_green_split_summary(
        artifact_dir, "gplight", last_n=args.last_n, stage="train"
    )
    result = enrich_result(
        result,
        method="gplight",
        group="gplight",
        seed=args.seed,
        episodes=args.episodes,
        artifact_dir=artifact_dir,
    )
    summary_path = os.path.join(C.OUTPUT_DIR, "comparison_group_summary.csv")
    _write_csv(summary_path, [result])
    print(
        f"[gplight] eff={result.get('efficiency')} "
        f"equalTT={result.get('total_travel_time_equal_weight_s')} "
        f"eqCR={result.get('completion_rate_equal_weight_demand')} "
        f"Tinter={result.get('theil_inter')} Tintra={result.get('theil_intra')}"
    )
    print(f"[gplight] wrote {summary_path}")
