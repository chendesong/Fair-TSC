"""Evaluate one frozen policy on the omegas of a split (change list 1.19
steps 3, 5, 6 and 1.20).

For every omega it stores raw per-intersection data so all paper metrics
can be recomputed later:

  episode_rows.csv       one row per (method, train seed, omega)
      efficiency : mean person queue, vehicle / pedestrian waiting time
                   (tripinfo incl. unfinished trips), completion rate,
                   teleports
      violations : realized red-light crossing events (count, per hour),
                   pedestrian waiting time (sum of sampled crosswalk queues
                   x dt per departed pedestrian; SUMO tripinfo does not
                   report pedestrian waiting at signals)
      fairness   : inter Theil of the sacrifice gaps, max / mean gap
                   (needs NC records of the same omega)
  intersection_rows.csv  one row per (method, train seed, omega, intersection)
      return, mean/max person queue, max pedestrian / vehicle wait,
      violations, sacrifice gap, min/max/mean green of each phase per cycle
  steps/omega_XXX.npz    per-step [N_step, N] arrays (rewards, queues, ...)

With --save-nc-dir the per-step rewards are also written as NC records
(record_nc_reference.py uses this for pi_NC on all 82 omegas).
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import dataclasses
import re
import time
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional

import numpy as np
import torch

import config as C
from fairness import phase_mean_waits, phase_intra, phase_values, theil_t_index, sacrifice_gaps
from nc_reference import NCReference, save_record
from networks import SharedActor
from rollout import phase_duration_stats, run_episode
from scenarios import load_manifest, omegas_for
from sumo_env import FairTSCEnv


def load_actor(ckpt_path: str, env, device):
    try:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    except TypeError:
        ckpt = torch.load(ckpt_path, map_location=device)
    for key, cur in (("local_obs_dim", env.local_obs_dim), ("num_agents", env.num_agents),
                     ("action_dim", env.action_dim)):
        if key in ckpt and int(ckpt[key]) != int(cur):
            raise ValueError(f"{ckpt_path}: {key}={ckpt[key]} but env has {cur}")
    dt = (ckpt.get("config") or {}).get("DELTA_TIME")
    if dt is not None and int(dt) != int(C.DELTA_TIME):
        raise ValueError(f"{ckpt_path}: trained with DELTA_TIME={dt} but eval uses {C.DELTA_TIME}; "
                         f"set FAIR_TSC_DELTA_TIME={dt}")
    if ckpt.get("agent_ids") and list(ckpt["agent_ids"]) != list(env.agent_ids):
        raise ValueError(f"{ckpt_path}: agent order differs from env")
    actor = SharedActor(env.local_obs_dim, env.num_agents, env.action_dim, ckpt.get("actor_hidden", C.ACTOR_HIDDEN))
    actor.load_state_dict(ckpt["actor"])
    actor.to(device).eval()
    return actor, ckpt


def parse_tripinfo(path: str, ped_cutoff: Optional[float] = None) -> Dict[str, float]:
    """Vehicle and pedestrian waiting times from SUMO tripinfo output."""
    veh_wait, veh_unfinished, ped_wait, veh_loss, veh_dur = [], 0, [], [], []
    if path and os.path.exists(path) and os.path.getsize(path) > 0:
        for _ev, elem in ET.iterparse(path, events=("end",)):
            if elem.tag == "tripinfo":
                if float(elem.attrib.get("depart", -1) or -1) < 0:   # never inserted
                    elem.clear()
                    continue
                veh_wait.append(float(elem.attrib.get("waitingTime", 0.0)))
                veh_loss.append(float(elem.attrib.get("timeLoss", 0.0)))
                veh_dur.append(float(elem.attrib.get("duration", 0.0)))
                if elem.attrib.get("arrival", "") in ("-1", "-1.00"):
                    veh_unfinished += 1
                elem.clear()
            elif elem.tag == "personinfo":
                # walk waitingTime does not include waiting at signals, so
                # only the number of departed pedestrians is used here;
                # write-unfinished also lists never-departed persons (depart<0)
                dep = float(elem.attrib.get("depart", -1) or -1)
                if dep >= 0 and (ped_cutoff is None or dep < ped_cutoff):   # later ones are removed in the clearing phase
                    ped_wait.append(1)
                elem.clear()
    return {
        "veh_trips": len(veh_wait),
        "veh_unfinished_in_tripinfo": veh_unfinished,
        "veh_wait_mean_s": float(np.mean(veh_wait)) if veh_wait else float("nan"),
        "veh_time_loss_mean_s": float(np.mean(veh_loss)) if veh_loss else float("nan"),
        "veh_duration_mean_s": float(np.mean(veh_dur)) if veh_dur else float("nan"),
        "ped_trips": len(ped_wait),
    }


def truncate_routes(src: str, dst: str, cutoff: float) -> None:
    """Copy a route file without the vehicles that depart at or after ``cutoff``.  Pedestrian flows are
    left as they are (changing their end shifts earlier departures); run_episode removes late pedestrians."""
    out, skip = [], False
    with open(src, encoding="utf-8") as f:
        for line in f:
            if skip:
                skip = "</vehicle>" not in line
                continue
            m = re.search(r'<vehicle [^>]*depart="([0-9.]+)"', line)
            if m and float(m.group(1)) >= cutoff:
                skip = "/>" not in line and "</vehicle>" not in line
                continue
            out.append(line)
    with open(dst, "w", encoding="utf-8", newline="\n") as f:
        f.writelines(out)


def evaluate(
    ckpt: str,
    split: str,
    out_dir: str,
    *,
    method: Optional[str] = None,
    train_seed: Optional[int] = None,
    nc_dir: Optional[str] = None,
    save_nc_dir: Optional[str] = None,
    deterministic: bool = C.EVAL_DETERMINISTIC,
    omega_ids: Optional[List[int]] = None,
    keep_tripinfo: bool = False,
    drain_max: int = 0,
) -> str:
    """drain_max > 0: demand stops at the end of the control window and the policy keeps running until the
    network is empty (at most drain_max more seconds).  The control-window columns are the same as without it;
    the tripinfo means, ped_wait_mean_s and the *_clear / *_total_s columns cover every trip to its end."""
    device = torch.device("cpu")
    manifest = load_manifest()
    omegas = omegas_for(split, manifest)
    if omega_ids:
        omegas = [o for o in omegas if o.omega_id in set(omega_ids)]
    if not omegas:
        raise ValueError(f"no omegas for split={split} ids={omega_ids}")
    os.makedirs(out_dir, exist_ok=True)
    step_dir = os.path.join(out_dir, "steps")
    trip_dir = os.path.join(out_dir, "tripinfo")
    os.makedirs(step_dir, exist_ok=True)
    os.makedirs(trip_dir, exist_ok=True)

    n_win = C.STEPS_PER_EPISODE
    win_seconds = float(C.NUM_SECONDS)
    if drain_max > 0:
        route_dir = os.path.join(out_dir, "routes_cut")
        os.makedirs(route_dir, exist_ok=True)
        cut = []
        for o in omegas:
            dst = os.path.join(route_dir, f"omega_{o.omega_id:03d}.rou.xml")
            truncate_routes(o.route_file, dst, float(C.WARMUP_SECONDS) + win_seconds)
            cut.append(dataclasses.replace(o, route_file=dst))
        omegas = cut
        env = FairTSCEnv(net_file=C.NET_FILE, route_file=omegas[0].route_file, num_seconds=C.NUM_SECONDS + int(drain_max))
    else:
        env = FairTSCEnv(net_file=C.NET_FILE, route_file=omegas[0].route_file)
    actor, meta = load_actor(ckpt, env, device)
    method = method or meta.get("method", "policy")
    if train_seed is None:
        train_seed = (meta.get("config") or {}).get("SEED", -1)
    nc = NCReference(nc_dir, env.agent_ids, C.STEPS_PER_EPISODE) if nc_dir else None

    ep_path = os.path.join(out_dir, "episode_rows.csv")
    ix_path = os.path.join(out_dir, "intersection_rows.csv")
    ep_f = ix_f = None
    ep_w = ix_w = None
    t0 = time.time()
    try:
        for o in omegas:
            if deterministic is False:
                torch.manual_seed(int(o.sumo_seed))   # reproducible sampled actions per omega
            trip_path = os.path.join(trip_dir, f"omega_{o.omega_id:03d}.xml")
            env.set_additional_sumo_cmd(
                f"--tripinfo-output {trip_path} --tripinfo-output.write-unfinished true"
            )
            if C.SUFF_PERSON:   # per-person excess over the line, recorded as ped_over_sum / veh_over_sum
                pl = C.SUFF_PED_LINE
                if C.SUFF_NATIVE:
                    from fairness import native_ped_lines
                    pl = native_ped_lines(nc.measure(o.omega_id, C.SUFF_NATIVE_KEY), C.SUFF_PED_LINE,
                                          C.SUFF_NATIVE_MIN, C.SUFF_NATIVE_MAX)
                env.set_over_lines(pl, C.SUFF_VEH_LINE)
            rec = run_episode(env, actor, o, device, deterministic=deterministic, measure="detailed",
                              stop_when_empty_after=n_win if drain_max > 0 else None)
            env.close()   # flushes tripinfo; env is rebuilt on the next reset
            trip = parse_tripinfo(trip_path, float(C.WARMUP_SECONDS) + win_seconds if drain_max > 0 else None)
            if not keep_tripinfo:
                try:
                    os.remove(trip_path)
                except OSError:
                    pass

            R_all = rec.raw_rewards                           # [T_all, N], window + clearing phase
            m_all = rec.measures
            R = R_all[:n_win]                                 # control window
            m = {k: v[:n_win] for k, v in m_all.items()}
            left = float(rec.clear.get("veh_left", 0.0))
            person_q = -R                                     # psi*veh + ped queue
            G = R.sum(axis=0)
            viol = np.asarray([rec.risk_events_per_agent.get(a, 0) for a in env.agent_ids], dtype=np.float64)
            gaps = None
            if nc is not None and nc.has(o.omega_id):
                gaps = sacrifice_gaps(nc.rewards(o.omega_id), R)
            if save_nc_dir:
                save_record(save_nc_dir, o, env.agent_ids, R, {
                    "ckpt": os.path.abspath(ckpt), "method": method, "deterministic": deterministic,
                    "violations": C.VIOLATIONS_ENABLED, "viol_model": C.VIOL_MODEL,
                    "psi_occ": C.PSI_OCC, "cycle_length": C.CYCLE_LENGTH,
                })
            np.savez_compressed(
                os.path.join(step_dir, f"omega_{o.omega_id:03d}.npz"),
                raw_rewards=R, agent_ids=np.asarray(env.agent_ids), **m,
                **({"raw_rewards_all": R_all, "ped_queue_all": m_all["ped_queue"], "veh_queue_all": m_all["veh_queue"]}
                   if drain_max > 0 else {}),
            )
            phase = phase_duration_stats(rec.cycle_logs, env.agent_ids)
            pw = phase_mean_waits(m["phase_wait_sum"].sum(axis=0), m["phase_wait_cnt"].sum(axis=0))   # [N, 3]
            pv = phase_values(m["phase_wait_sum"].sum(axis=0), m["phase_wait_cnt"].sum(axis=0),
                              C.INTRA_BASIS, C.PSI_OCC)
            t_intra = np.asarray([phase_intra(pv[i], C.THEIL_EPS, C.INTRA_METRIC) for i in range(len(env.agent_ids))])
            # mean queue per phase in persons (vehicles x psi_occ), network mean over intersections
            pqi = phase_values(m["phase_wait_sum"].sum(axis=0), m["phase_wait_cnt"].sum(axis=0),
                               "queue", C.PSI_OCC) / win_seconds                  # [N, 3]
            pq = pqi.mean(axis=0)
            hours = win_seconds / 3600.0
            departed = rec.sim_metrics.get("departed_total", 0.0)
            arrived = rec.sim_metrics.get("arrived_total", 0.0)
            base = {
                "method": method, "train_seed": train_seed, "ckpt": os.path.abspath(ckpt),
                "split": o.split, "omega_id": o.omega_id, "block": o.block, "x0": o.x0, "y0": o.y0,
                "k": o.k, "flow_level": o.flow_level, "deterministic": int(deterministic),
            }
            ep = {
                **base,
                "n_steps": n_win,
                "network_return": float(G.sum()),
                "person_queue_mean": float(person_q.sum(axis=1).mean()),
                "person_queue_per_intersection_mean": float(person_q.mean()),
                "veh_queue_mean": float(m["veh_queue"].sum(axis=1).mean()),
                "ped_queue_mean": float(m["ped_queue"].sum(axis=1).mean()),
                **trip,
                # pedestrian delay at crosswalks: sum_t ped_queue(t) * dt
                # (queue sampled at every decision epoch), per departed pedestrian
                "ped_wait_mean_s": float(m_all["ped_queue"].sum() * env.delta_time / trip["ped_trips"])
                if trip["ped_trips"] else float("nan"),
                "completion_rate_departed": arrived / departed if departed > 0 else float("nan"),
                "completion_rate_demand": arrived / o.n_vehicles if o.n_vehicles > 0 else float("nan"),
                "departed_total": departed,
                "arrived_total": arrived,
                "teleported_total": rec.sim_metrics.get("teleported_total", 0.0),
                "violations_total": float(viol.sum()),
                "veh_red_runs_total": float(sum(rec.veh_rlr_per_agent.values())),
                "veh_red_runs_per_1000": float(rec.risk_summary.get("veh_red_runs_per_1000_entries", 0.0)),
                "violations_per_hour": float(viol.sum()) / hours,
                "violation_vehicle_slowdowns": rec.risk_summary.get("risk_vehicle_slowdowns", 0),
                "violation_conflicts": rec.risk_summary.get("risk_conflicts", 0),
                "violators_total": rec.risk_summary.get("risk_violators", 0),
                "red_arrivals": rec.risk_summary.get("risk_red_arrivals", 0),
                "viol_mean_p": rec.risk_summary.get("risk_mean_p", 0.0),
                "T_inter": theil_t_index(gaps, eps=C.THEIL_EPS) if gaps is not None else float("nan"),
                "gap_max": float(gaps.max()) if gaps is not None else float("nan"),
                "gap_mean": float(gaps.mean()) if gaps is not None else float("nan"),
                "T_intra": float(t_intra.mean()),
                "T_intra_max": float(t_intra.max()),
                "wait_ns_s": float(np.nanmean(pw[:, 0])),
                "wait_ew_s": float(np.nanmean(pw[:, 1])),
                "wait_ped_s": float(np.nanmean(pw[:, 2])),
                "queue_ns": float(pq[0]), "queue_ew": float(pq[1]), "queue_ped": float(pq[2]),
                "forced_advances": sum(c["forced_advances"] for c in rec.control_counters.values()),
                "ignored_requests": sum(c["ignored_requests"] for c in rec.control_counters.values()),
            }
            if drain_max > 0:
                # clearing phase: everything that entered before the end of the window, followed to its end
                ep.update({
                    "clear_seconds": (rec.n_steps - n_win) * env.delta_time,
                    "cleared": int(left == 0 and trip["veh_unfinished_in_tripinfo"] == 0),
                    "veh_left_at_cap": left,
                    "arrived_clear": rec.clear.get("arrived", float("nan")),
                    "violations_clear": rec.clear.get("violations", float("nan")),
                    "violators_clear": rec.clear.get("violators", float("nan")),
                    "veh_red_runs_clear": rec.clear.get("veh_red_runs", float("nan")),
                    "network_return_clear": float(R_all.sum()),
                    "person_wait_total_s": float(-R_all.sum() * env.delta_time),
                    "veh_wait_total_s": float(m_all["veh_queue"].sum() * env.delta_time),
                    "ped_wait_total_s": float(m_all["ped_queue"].sum() * env.delta_time),
                })
            ix_rows = []
            for i, a in enumerate(env.agent_ids):
                ix_rows.append({
                    **base,
                    "agent": a,
                    "return": float(G[i]),
                    "person_queue_mean": float(person_q[:, i].mean()),
                    "person_queue_max": float(person_q[:, i].max()),
                    "veh_queue_mean": float(m["veh_queue"][:, i].mean()),
                    "ped_queue_mean": float(m["ped_queue"][:, i].mean()),
                    "ped_wait_max_s": float(m["ped_wait_max"][:, i].max()),
                    "veh_wait_max_s": float(m["veh_wait_max"][:, i].max()),
                    "violations": float(viol[i]),
                    "veh_red_runs": float(rec.veh_rlr_per_agent.get(a, 0)),
                    "gap": float(gaps[i]) if gaps is not None else float("nan"),
                    "T_intra": float(t_intra[i]),
                    "wait_ns_s": float(pw[i, 0]),
                    "wait_ew_s": float(pw[i, 1]),
                    "wait_ped_s": float(pw[i, 2]),
                    "queue_ns": float(pqi[i, 0]), "queue_ew": float(pqi[i, 1]), "queue_ped": float(pqi[i, 2]),
                    "forced_advances": rec.control_counters[a]["forced_advances"],
                    "ignored_requests": rec.control_counters[a]["ignored_requests"],
                    **phase[a],
                })
            if ep_w is None:
                ep_f = open(ep_path, "w", newline="", encoding="utf-8")
                ep_w = csv.DictWriter(ep_f, fieldnames=list(ep.keys()))
                ep_w.writeheader()
                ix_f = open(ix_path, "w", newline="", encoding="utf-8")
                ix_w = csv.DictWriter(ix_f, fieldnames=list(ix_rows[0].keys()))
                ix_w.writeheader()
            ep_w.writerow(ep)
            ix_w.writerows(ix_rows)
            ep_f.flush()
            ix_f.flush()
            print(
                f"[eval {method}] omega={o.omega_id:3d} {o.split}/{o.block}/k{o.k} "
                f"Q={ep['person_queue_mean']:.1f} vehW={ep['veh_wait_mean_s']:.1f} pedW={ep['ped_wait_mean_s']:.1f} "
                f"viol={ep['violations_total']:.0f} rlr={ep['veh_red_runs_total']:.0f} tel={ep['teleported_total']:.0f} Tinter={ep['T_inter']:.4f} "
                f"Tintra={ep['T_intra']:.4f} "
                f"t={time.time() - t0:.0f}s",
                flush=True,
            )
    finally:
        for f in (ep_f, ix_f):
            if f is not None:
                f.close()
        env.close()
    with open(os.path.join(out_dir, "eval_config.json"), "w", encoding="utf-8") as f:
        json.dump({"ckpt": os.path.abspath(ckpt), "split": split, "method": method, "train_seed": train_seed,
                   "nc_dir": nc_dir, "save_nc_dir": save_nc_dir, "deterministic": deterministic,
                   "omegas": [o.omega_id for o in omegas], "wall_time_s": time.time() - t0,
                   "config": C.snapshot()}, f, indent=2, default=str)
    return out_dir


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--split", default="test", help="train | val | test | all | comma list")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--method", default=None)
    p.add_argument("--train-seed", type=int, default=None)
    p.add_argument("--nc-dir", default=C.NC_DIR or None)
    p.add_argument("--save-nc-dir", default=None)
    p.add_argument("--omega-ids", type=int, nargs="*", default=None)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--deterministic", dest="deterministic", action="store_true", default=C.EVAL_DETERMINISTIC)
    g.add_argument("--stochastic", dest="deterministic", action="store_false")
    p.add_argument("--keep-tripinfo", action="store_true")
    p.add_argument("--drain-max", type=int, default=0,
                   help="seconds; > 0: stop demand at the end of the window and run on until the network is empty")
    return p.parse_args()


def main():
    a = parse_args()
    evaluate(a.ckpt, a.split, a.out_dir, method=a.method, train_seed=a.train_seed, nc_dir=a.nc_dir,
             save_nc_dir=a.save_nc_dir, deterministic=a.deterministic, omega_ids=a.omega_ids, drain_max=a.drain_max,
             keep_tripinfo=a.keep_tripinfo)


if __name__ == "__main__":
    main()
