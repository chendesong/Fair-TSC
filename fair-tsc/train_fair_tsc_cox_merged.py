"""Training for Fair-TSC, its ablations, the fairness-definition baselines,
pure MAPPO and the IPPO reference pi_NC (paper Algorithm 1; change list
1.10-1.19).

All methods: fixed-cycle hold/advance control, person-based reward,
Cox-Weibull violations during training, one train omega drawn per episode
from the 40 real-demand train omegas.

    FAIR_TSC_FAIRNESS_TYPE=sacrifice_theil  Fair-TSC (needs FAIR_TSC_NC_DIR; optional FAIR_TSC_T_REF[_FILE])
    FAIR_TSC_FAIRNESS_TYPE=none             pure MAPPO
    FAIR_TSC_FAIRNESS_TYPE=abs_queue        absolute fairness (FAIR_TSC_ABS_QUEUE_SIGMA)
    FAIR_TSC_FAIRNESS_TYPE=minimax          worst intersection (FAIR_TSC_MINIMAX_C_TARGET)
    FAIR_TSC_CREDIT=temporal|none|per_agent Gamma(t), whole-episode cost per step, or per-intersection positive Theil term
    FAIR_TSC_LAMBDA=pid|fixed               PID-Lagrangian or FAIR_TSC_FIXED_LAMBDA
    FAIR_TSC_INTRA=1                        add the intra-intersection constraint (phase-wait Theil
                                            <= FAIR_TSC_INTRA_C_TARGET, own PID, per-intersection credit)

IPPO (pi_NC) is trained by train_ippo_baseline.py, which calls train("ippo").

Per episode k (Algorithm 1):
    collect one episode on omega_k -> GAE efficiency advantages A_i(t)
    -> normalise A over the episode batch
    -> cost C_k (T_inter from R^NC(.;omega_k) and R(.)) -> lambda_k (PID)
    -> A_fair = A_norm - lambda_k * Gamma(t) -> PPO (no further normalisation)
    -> critic on unshaped efficiency returns.
"""

from __future__ import annotations

import csv
import json
import os
import platform
import time
from typing import Dict, Optional

import numpy as np
import torch

import config as C
from fairness import (
    PIDFairnessController,
    apply_fair_credit,
    credit_per_step,
    intra_credit_per_step,
    intra_theil_credit,
    minimax_credit,
    jain_credit,
    sufficiency_credit,
    excess_credit,
    native_ped_lines,
    onesided_sacrifice_credit,
    per_agent_theil_credit,
    normalize_advantages,
    sacrifice_theil_credit,
    person_jain_credit,
    GridPenalty,
    person_worst_excess,
    phase_sufficiency_excess,
)
from nc_reference import NCReference
from networks import SharedActor, SharedCritic
from ppo_core import ppo_update
from rollout import _critic_batch, finish_buffer, run_episode
from rollout_buffer import RolloutBuffer
from scenarios import TrainOmegaSampler, convergence_omegas, load_manifest, omegas_for
from sumo_env import FairTSCEnv


def method_name(kind: str) -> str:
    if kind == "ippo":
        return "ippo"
    _SC = {"inter": "", "phase": "phase", "person": "per", "veh": "veh"}[C.SCALE]
    base = {
        "none": "mappo",
        "sacrifice_theil": "fair_tsc",
        "abs_queue": "absq",
        "minimax": "minimax" + _SC,
        "sufficiency": "suffr" + ("nat" if C.SUFF_NATIVE else "") if C.SUFF_REWARD else ("suffper" if C.SUFF_PERSON or C.SCALE == "person" else "suff" + _SC) + ("nat" if C.SUFF_NATIVE else "")
                       if C.SUFF_VEH_LINE > 0 else "suffped",
        "proportional": "propfair",
        "jain": "jain" + _SC,
        "grid": ("lw" if C.GRID_BASE == "wait" else "g") + C.GRID_ISM + C.SCALE,
        "prior_sq": "prior" + C.SCALE,
        "util_wait": "util" + C.SCALE,
        "wait_sq": "waitsq",
        "sacrifice_onesided": "sacone",
    }[C.FAIRNESS_TYPE]
    if C.FAIRNESS_TYPE in {"sacrifice_theil", "minimax"}:
        if C.LAMBDA_MODE == "fixed":
            base += f"_fixlam{C.FIXED_LAMBDA:g}"
        if C.CREDIT == "none":
            base += "_nocredit"
        elif C.CREDIT == "per_agent":
            base += "_agentcredit"
    if C.SUFF_EXTRA and C.FAIRNESS_TYPE not in {"none", "sufficiency"}:
        base += "_suff"
    if C.VF:
        base += "vf"
    if C.INTRA_FAIR:
        base = "intra" if C.FAIRNESS_TYPE == "none" else base + "_intra"
        if C.INTRA_METRIC != "theil":
            base += "_" + C.INTRA_METRIC
        if C.INTRA_BASIS != "wait":
            base += "_" + C.INTRA_BASIS
    return base


def check_settings(kind: str) -> None:
    if kind == "ippo":
        return
    if C.FAIRNESS_TYPE in {"sacrifice_theil", "sacrifice_onesided"} and not C.NC_DIR:
        raise ValueError("Fair-TSC needs FAIR_TSC_NC_DIR (NC records from record_nc_reference.py)")
    if C.FAIRNESS_TYPE == "sacrifice_theil" and not C.T_REF > 0:
        raise ValueError("FAIR_TSC_T_REF must be > 0 (1 = raw T_inter)")
    if C.FAIRNESS_TYPE == "prior_sq" and C.SCALE == "person":
        raise ValueError("prior_sq at person scale is FAIR_TSC_FAIRNESS_TYPE=wait_sq")
    if C.FAIRNESS_TYPE == "util_wait" and C.SCALE == "inter":
        raise ValueError("util_wait needs FAIR_TSC_SCALE phase or person (inter = pure MAPPO)")
    if C.INTRA_FAIR and C.CREDIT not in {"temporal", "none"}:
        raise ValueError("FAIR_TSC_INTRA needs FAIR_TSC_CREDIT temporal or none")


def save_checkpoint(path, kind, actor, critic, env, episode, global_step, pid=None, extra=None, pid_intra=None):
    torch.save(
        {
            "method": method_name(kind),
            "kind": kind,
            "episode": int(episode),
            "global_step": int(global_step),
            "actor": actor.state_dict(),
            "critic": critic.state_dict(),
            "critic_input": "local" if kind == "ippo" else "global",
            "local_obs_dim": env.local_obs_dim,
            "global_obs_dim": env.global_obs_dim,
            "num_agents": env.num_agents,
            "action_dim": env.action_dim,
            "agent_ids": list(env.agent_ids),
            "actor_hidden": C.ACTOR_HIDDEN,
            "critic_hidden": C.CRITIC_HIDDEN,
            "pid": None if pid is None else pid.state_dict(),
            "pid_intra": None if pid_intra is None else pid_intra.state_dict(),
            "config": C.snapshot(),
            **(extra or {}),
        },
        path,
    )


def write_run_config(path: str, payload: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2, sort_keys=True, default=str)


def _ppo(actor, critic, opt_a, opt_c, buffer):
    return ppo_update(
        actor=actor,
        critic=critic,
        actor_optim=opt_a,
        critic_optim=opt_c,
        buffer=buffer,
        ppo_epochs=C.PPO_EPOCHS,
        minibatch_size=C.MINIBATCH_SIZE,
        clip_eps=C.CLIP_EPS,
        entropy_coeff=C.ENTROPY_COEFF,
        vf_coeff=C.VF_COEFF,
        grad_clip=C.GRAD_CLIP,
        normalize_adv=False,   # normalised before the fairness term (change list 1.16)
    )


def train(kind: str = "marl") -> str:
    """kind = 'marl' (MAPPO family, centralised critic) or 'ippo' (pi_NC)."""
    check_settings(kind)
    torch.manual_seed(C.SEED)
    np.random.seed(C.SEED)
    device = torch.device("cpu")
    name = method_name(kind)
    run = C.run_name(name)
    out_dir = os.path.join(C.OUTPUT_ROOT, run)
    ckpt_dir = os.path.join(C.CKPT_ROOT, run)
    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(ckpt_dir, exist_ok=True)

    manifest = load_manifest()
    sampler = TrainOmegaSampler(C.SEED, manifest)
    first = sampler.pool[0]
    env = FairTSCEnv(net_file=C.NET_FILE, route_file=first.route_file)
    n_step = C.STEPS_PER_EPISODE

    critic_input = "local" if kind == "ippo" else "global"
    critic_dim = env.local_obs_dim if kind == "ippo" else env.global_obs_dim
    actor = SharedActor(env.local_obs_dim, env.num_agents, env.action_dim, C.ACTOR_HIDDEN).to(device)
    critic = SharedCritic(critic_dim, env.num_agents, C.CRITIC_HIDDEN).to(device)
    opt_a = torch.optim.Adam(actor.parameters(), lr=C.ACTOR_LR)
    opt_c = torch.optim.Adam(critic.parameters(), lr=C.CRITIC_LR)
    use_vf = C.VF and kind != "ippo"
    if use_vf:                                # VF-MAPPO: cost critic and Lagrange multiplier
        cost_critic = SharedCritic(critic_dim, env.num_agents, C.CRITIC_HIDDEN).to(device)
        opt_cc = torch.optim.Adam(cost_critic.parameters(), lr=C.CRITIC_LR)
        vf_lam = float(C.VF_LAM0)

    fair_type = "none" if kind == "ippo" else C.FAIRNESS_TYPE
    if kind == "ippo" and C.FAIRNESS_TYPE == "grid" and C.GRID_ISM == "util":
        fair_type = "grid"                   # IPPO on the waiting-time sum instead of the queue (12-24)
    if C.SUFF_NATIVE and (fair_type != "sufficiency" or not C.NC_DIR):
        raise ValueError("FAIR_TSC_SUFF_NATIVE=1 needs FAIR_TSC_FAIRNESS_TYPE=sufficiency and FAIR_TSC_NC_DIR")
    nc = None
    if C.NC_DIR and kind != "ippo":
        nc = NCReference(C.NC_DIR, env.agent_ids, n_step)
        if fair_type in {"sacrifice_theil", "sacrifice_onesided"} or C.SUFF_NATIVE:
            nc.require(sampler.pool)   # common random numbers: every train omega
    pid = None
    suff_reward = fair_type == "sufficiency" and C.SUFF_REWARD
    if fair_type in {"sacrifice_theil", "minimax", "sufficiency", "jain", "sacrifice_onesided"} and C.LAMBDA_MODE == "pid"             and not suff_reward:
        pid = PIDFairnessController(
            target=C.MINIMAX_C_TARGET if fair_type == "minimax" else C.FAIR_C_TARGET,
            kp=C.PID_KP,
            ki=C.PID_KI,
            kd=C.PID_KD,
            lambda_max=C.PID_LAMBDA_MAX,
            integral_max=C.PID_INTEGRAL_MAX,
            ema_beta=C.PID_EMA_BETA,
        )
    abs_sigma = C.ABS_QUEUE_SIGMA if fair_type == "abs_queue" else None
    shape = None
    if fair_type == "prior_sq":
        shape = ("inter_sq" if C.SCALE == "inter" else "phase_sq", C.SHAPE_COEF)
    elif fair_type == "util_wait":
        shape = ("wait_sum" if C.SCALE == "person" else "phase_wait", C.SHAPE_COEF)
    suff_person = C.SUFF_PERSON or C.SCALE == "person"
    grid = None
    if fair_type == "grid":
        grid = GridPenalty(C.GRID_ISM, C.SCALE, env.delta_time, C.PSI_OCC, C.GRID_LINE_INTER, C.GRID_LINE_PHASE, C.GRID_THRESH,
                           C.GRID_SAC_TOL)
        if C.GRID_ISM == "sac":
            if nc is None:
                raise ValueError("FAIR_TSC_GRID_ISM=sac needs FAIR_TSC_NC_DIR")
            nc.require(sampler.pool)
    use_suff2 = C.SUFF_EXTRA and fair_type not in {"none", "sufficiency"}
    pid_suff = None
    if use_suff2:
        pid_suff = PIDFairnessController(
            target=C.SUFF_C_TARGET, kp=C.PID_KP, ki=C.PID_KI, kd=C.PID_KD, lambda_max=C.PID_LAMBDA_MAX,
            integral_max=C.PID_INTEGRAL_MAX, ema_beta=C.PID_EMA_BETA,
        )
    suff_extra = lambda: None if pid_suff is None else {"pid_suff": pid_suff.state_dict()}
    measure_intra = kind != "ippo"          # T_intra is logged for every MAPPO-family run
    use_intra = measure_intra and C.INTRA_FAIR
    pid_intra = None
    if use_intra and C.LAMBDA_MODE == "pid":
        pid_intra = PIDFairnessController(
            target=C.INTRA_C_TARGET,
            kp=C.PID_KP,
            ki=C.PID_KI,
            kd=C.PID_KD,
            lambda_max=C.INTRA_LAMBDA_MAX,
            integral_max=C.INTRA_INTEGRAL_MAX,
            ema_beta=C.PID_EMA_BETA,
        )

    t_start = time.time()
    run_cfg = {
        "method": name,
        "kind": kind,
        "fairness_type": fair_type,
        "intra_fair": bool(use_intra),
        "credit": C.CREDIT,
        "lambda_mode": C.LAMBDA_MODE,
        "train_seed": C.SEED,
        "out_dir": out_dir,
        "ckpt_dir": ckpt_dir,
        "num_train_omegas": len(sampler.pool),
        "train_flow": C.TRAIN_FLOW,
        "T_ref": C.T_REF if fair_type == "sacrifice_theil" else None,
        "agent_ids": env.agent_ids,
        "local_obs_dim": env.local_obs_dim,
        "critic_input_dim": critic_dim,
        "action_dim": env.action_dim,
        "host": platform.node(),
        "start_time": time.strftime("%Y-%m-%d %H:%M:%S"),
        "config": C.snapshot(),
    }
    cfg_path = os.path.join(out_dir, "run_config.json")
    write_run_config(cfg_path, run_cfg)
    print(f"[{name}] out={out_dir}")
    print(f"[{name}] agents={env.num_agents} D_l={env.local_obs_dim} D_critic={critic_dim} A={env.action_dim}")

    log_fields = [
        "episode", "global_step", "wall_time_s", "omega_id", "block", "k",
        "return_mean", "return_min", "return_max", "train_reward_mean",
        "T_inter", "gap_mean", "gap_max", "fair_cost", "gamma_mean", "gamma_min", "gamma_max",
        "lambda_fair", "C_fair_ema", "pid_error", "pid_integral", "pid_derivative",
        "T_intra", "intra_max", "lambda_intra", "C_intra_ema", "suff_cost", "lambda_suff",
        "wait_ns", "wait_ew", "wait_ped",
        "risk_events", "veh_red_runs", "risk_vehicle_slowdowns", "teleported_total", "departed_total", "arrived_total",
        "forced_advances", "ignored_requests",
        "reward_norm_std", "adv_mean_raw", "adv_std_raw",
        "policy_loss", "value_loss", "entropy", "approx_kl", "clip_frac", "explained_var",
    ]
    log_f = open(os.path.join(out_dir, "train_log.csv"), "w", newline="", encoding="utf-8")
    log_w = csv.DictWriter(log_f, fieldnames=log_fields)
    log_w.writeheader()
    agent_f = open(os.path.join(out_dir, "per_agent_log.csv"), "w", newline="", encoding="utf-8")
    agent_w = csv.DictWriter(agent_f, fieldnames=["episode", "omega_id", "agent", "return", "gap"])
    agent_w.writeheader()
    conv_f = conv_w = None
    conv_omegas = []
    if kind == "ippo" and C.CONV_EVAL_EVERY_N > 0:
        conv_omegas = convergence_omegas(C.CONV_EVAL_K, manifest)
        conv_f = open(os.path.join(out_dir, "convergence_eval.csv"), "w", newline="", encoding="utf-8")
        conv_w = csv.DictWriter(
            conv_f, fieldnames=["episode", "global_step", "omega_id", "block", "k", "network_return", "deterministic"]
        )
        conv_w.writeheader()

    episode = 0
    global_step = 0
    if C.INIT_CKPT:
        init = torch.load(C.INIT_CKPT, map_location=device, weights_only=False)
        if init.get("critic_input") != critic_input or init.get("num_agents") != env.num_agents:
            raise ValueError(f"FAIR_TSC_INIT_CKPT does not match this run: {C.INIT_CKPT}")
        actor.load_state_dict(init["actor"])
        critic.load_state_dict(init["critic"])
        episode, global_step = int(init["episode"]), int(init["global_step"])
        for _ in range(episode):          # continue the omega sequence of this seed
            sampler.sample()
        print(f"[{name}] warm start from {C.INIT_CKPT} (episode {episode}, step {global_step})")
    try:
        while global_step < C.TOTAL_STEPS:
            omega = sampler.sample()
            buffer = RolloutBuffer(env.agent_ids, env.num_agents)
            ped_line = C.SUFF_PED_LINE
            if C.SUFF_NATIVE:
                ped_line = native_ped_lines(nc.measure(omega.omega_id, C.SUFF_NATIVE_KEY), C.SUFF_PED_LINE,
                                            C.SUFF_NATIVE_MIN, C.SUFF_NATIVE_MAX)
            if (suff_person and fair_type == "sufficiency") or (grid is not None and C.SCALE == "person" and C.GRID_ISM == "suff"):
                env.set_over_lines(ped_line, C.SUFF_VEH_LINE)
            if grid is not None and grid.ism == "sac":
                grid.set_reference(nc.measure(omega.omega_id, "wait_s1") if C.GRID_SAC_BASIS == "wait"
                                   else -nc.rewards(omega.omega_id))
            rec = run_episode(
                env, actor, omega, device,
                critic=critic, critic_input=critic_input, buffer=buffer,
                abs_queue_sigma=abs_sigma, phase_wait=measure_intra,
                log_reward=(fair_type == "proportional"),
                wait_sq_sigma=C.WAIT_SQ_SIGMA if fair_type == "wait_sq" else None,
                measure="detailed" if (fair_type in {"sufficiency", "jain", "minimax"} or use_suff2 or use_vf) else "none",
                shape=shape, grid=grid, grid_coef=C.SHAPE_COEF,
                grid_base_coef=C.GRID_BASE_COEF if C.GRID_BASE == "wait" else 0.0,
                suff_pen=(ped_line, C.SUFF_VEH_LINE, C.SHAPE_COEF) if suff_reward else None,
            )
            if rec.n_steps != n_step:
                raise RuntimeError(f"episode had {rec.n_steps} steps, expected {n_step}")
            global_step += rec.n_steps
            episode += 1
            reward_norm = finish_buffer(buffer, env, critic, rec, critic_input, device)
            adv_stats = normalize_advantages(buffer)

            # ── fairness cost and credit ─────────────────────────────
            row_fair = {"T_inter": np.nan, "gap_mean": np.nan, "gap_max": np.nan, "fair_cost": np.nan,
                        "gamma_mean": np.nan, "gamma_min": np.nan, "gamma_max": np.nan}
            gaps = None
            theil = None
            if nc is not None and nc.has(omega.omega_id):
                theil = sacrifice_theil_credit(
                    nc.rewards(omega.omega_id), rec.raw_rewards, C.STEPS_PER_CYCLE, C.THEIL_EPS
                )
                gaps = theil["gaps"]
                row_fair.update({"T_inter": theil["cost"], "gap_mean": float(gaps.mean()),
                                 "gap_max": float(gaps.max())})
            fair = None
            if fair_type == "sacrifice_theil":
                # T_ref = 1 by default (raw T_inter); optional MAPPO-relative scale
                fair = {"cost": theil["cost"] / C.T_REF, "gamma_t": theil["gamma_t"] / C.T_REF,
                        "agent_cost": per_agent_theil_credit(gaps, C.THEIL_EPS) / C.T_REF}
            elif fair_type == "sacrifice_onesided":
                fair = onesided_sacrifice_credit(nc.rewards(omega.omega_id), rec.raw_rewards, C.STEPS_PER_CYCLE, C.SAC_TOL)
                fair["cost"] = fair["cost"] / C.COST_REF
                fair["gamma_tn"] = fair["gamma_tn"] / C.COST_REF
            elif fair_type in {"minimax", "jain"}:
                M = rec.measures
                if C.SCALE == "phase":       # the 3 phases of the same intersection, per-intersection credit
                    fair = intra_theil_credit(M["phase_wait_sum"], M["phase_wait_cnt"], C.STEPS_PER_CYCLE, C.THEIL_EPS,
                                              "max" if fair_type == "minimax" else "jain", "wait", C.PSI_OCC)
                elif C.SCALE == "person" and fair_type == "minimax":
                    fair = excess_credit(person_worst_excess(M["wait_max"]), C.STEPS_PER_CYCLE)
                elif C.SCALE == "person":
                    fair = person_jain_credit(M["wait_n"], M["wait_s1"], M["wait_s2"], C.STEPS_PER_CYCLE)
                elif fair_type == "minimax":
                    fair = minimax_credit(-rec.raw_rewards, C.STEPS_PER_CYCLE)
                else:
                    fair = jain_credit(-rec.raw_rewards, C.STEPS_PER_CYCLE)
                fair["cost"] = fair["cost"] / C.COST_REF
                for k in ("gamma_t", "gamma_tn"):
                    if k in fair:
                        fair[k] = fair[k] / C.COST_REF
            elif fair_type == "sufficiency" and not suff_reward:
                if C.SCALE == "phase":
                    fair = excess_credit(phase_sufficiency_excess(rec.measures["ped_wait_max"], rec.measures["ph_wait_max"],
                                                                  ped_line, C.SUFF_VEH_LINE), C.STEPS_PER_CYCLE)
                elif suff_person:
                    fair = excess_credit(rec.measures["ped_over_sum"] + rec.measures["veh_over_sum"], C.STEPS_PER_CYCLE)
                else:
                    fair = sufficiency_credit(rec.measures["ped_wait_max"], rec.measures["veh_wait_max"],
                                              C.STEPS_PER_CYCLE, ped_line, C.SUFF_VEH_LINE)
                fair["cost"] = fair["cost"] / C.COST_REF
                fair["gamma_tn"] = fair["gamma_tn"] / C.COST_REF
            pid_stats = {"lambda_fair": 0.0}
            if fair is not None and episode <= C.FAIR_START_EP:
                row_fair["fair_cost"] = fair["cost"]          # logged only, constraint not active yet
            elif fair is not None:
                if pid is not None:
                    pid_stats = pid.update(fair["cost"])
                    lam = pid.lambda_value
                else:
                    lam = float(C.FIXED_LAMBDA)
                    pid_stats = {"lambda_fair": lam}
                if "gamma_tn" in fair:
                    credit = np.asarray(fair["gamma_tn"], dtype=np.float32)       # [T, N], per intersection
                else:
                    credit = credit_per_step(fair, C.CREDIT, rec.n_steps)
                apply_fair_credit(buffer, credit, lam)
                row_fair.update({"fair_cost": fair["cost"], "gamma_mean": float(credit.mean()),
                                 "gamma_min": float(credit.min()), "gamma_max": float(credit.max())})

            # ── VF-MAPPO constraint (Liu et al. 2025): cost critic, A_R - lambda A_C, gradient step on lambda ──
            if use_vf:
                fl = buffer.flat
                if C.VF_LAM_RESET:
                    vf_lam = float(C.VF_LAM0)
                cost = (np.asarray(rec.measures["veh_wait_max"], dtype=np.float64) >= C.VF_TH) * (C.DELTA_TIME / 10.0)   # [T, N]
                T_, N_ = cost.shape
                with torch.no_grad():
                    cv = cost_critic(fl["global_obs"], fl["agent_idx"]).cpu().numpy().astype(np.float64)
                    _, cb = _critic_batch(env, rec.final_obs, critic_input, device)
                    c_last = cost_critic(cb, torch.arange(env.num_agents, device=device)).cpu().numpy()
                si, ai = fl["step_idx"].cpu().numpy(), fl["agent_idx"].cpu().numpy()
                V = np.zeros((T_, N_)); V[si, ai] = cv
                A = np.zeros((T_, N_)); g = np.zeros(N_)
                for t in reversed(range(T_)):
                    nxt = c_last if t == T_ - 1 else V[t + 1]
                    g = cost[t] + C.GAMMA * nxt - V[t] + C.GAMMA * C.GAE_LAMBDA * g
                    A[t] = g
                Rc = A + V                                                   # cost-to-go targets
                A_std = (A - A.mean()) / (A.std() + 1e-5)
                apply_fair_credit(buffer, A_std.astype(np.float32), vf_lam)
                j_c = float(Rc.mean())
                pid_stats = {"lambda_fair": vf_lam, "C_fair_ema": j_c}
                row_fair.update({"fair_cost": float(cost.mean() * 10.0 / C.DELTA_TIME), "gamma_mean": float(A.mean()),
                                 "gamma_min": float(A.min()), "gamma_max": float(A.max())})
                for _ in range(C.VF_LAM_STEPS):
                    vf_lam = max(0.0, vf_lam + C.VF_LAM_LR * (j_c - C.VF_HC))
                ret_c = torch.as_tensor(Rc[si, ai], dtype=torch.float32, device=device)
                for _ in range(C.PPO_EPOCHS):
                    perm = torch.randperm(ret_c.shape[0], device=device)
                    for s0 in range(0, ret_c.shape[0], C.MINIBATCH_SIZE):
                        sel = perm[s0:s0 + C.MINIBATCH_SIZE]
                        loss_c = torch.nn.functional.mse_loss(cost_critic(fl["global_obs"][sel], fl["agent_idx"][sel]), ret_c[sel])
                        opt_cc.zero_grad(); loss_c.backward()
                        torch.nn.utils.clip_grad_norm_(cost_critic.parameters(), C.GRAD_CLIP); opt_cc.step()

            # ── optional second constraint: sufficiency within each intersection ──
            row_suff = {"suff_cost": np.nan, "lambda_suff": np.nan}
            if use_suff2:
                s2 = sufficiency_credit(rec.measures["ped_wait_max"], rec.measures["veh_wait_max"],
                                        C.STEPS_PER_CYCLE, C.SUFF_PED_LINE, C.SUFF_VEH_LINE)
                cost2 = s2["cost"] / C.SUFF_COST_REF
                pid_suff.update(cost2)
                apply_fair_credit(buffer, np.asarray(s2["gamma_tn"], dtype=np.float32) / C.SUFF_COST_REF,
                                  pid_suff.lambda_value)
                row_suff = {"suff_cost": cost2, "lambda_suff": pid_suff.lambda_value}

            # ── intra-intersection cost and per-intersection credit ──
            row_intra = {"T_intra": np.nan, "intra_max": np.nan, "lambda_intra": np.nan, "C_intra_ema": np.nan,
                         "wait_ns": np.nan, "wait_ew": np.nan, "wait_ped": np.nan}
            if measure_intra:
                intra = intra_theil_credit(rec.measures["phase_wait_sum"], rec.measures["phase_wait_cnt"],
                                           C.STEPS_PER_CYCLE, C.THEIL_EPS, C.INTRA_METRIC,
                                           C.INTRA_BASIS, C.PSI_OCC)
                mw = np.nanmean(intra["mean_waits"], axis=0)
                row_intra.update({"T_intra": intra["cost"], "intra_max": float(intra["per_agent"].max()),
                                  "wait_ns": float(mw[0]), "wait_ew": float(mw[1]), "wait_ped": float(mw[2])})
                if use_intra:
                    if pid_intra is not None:
                        st = pid_intra.update(intra["cost"])
                        lam_i = pid_intra.lambda_value
                        row_intra["C_intra_ema"] = st["C_fair_ema"]
                    else:
                        lam_i = float(C.FIXED_LAMBDA)
                    row_intra["lambda_intra"] = lam_i
                    apply_fair_credit(buffer, intra_credit_per_step(intra, C.CREDIT, rec.n_steps), lam_i)

            ppo_stats = _ppo(actor, critic, opt_a, opt_c, buffer)

            G = rec.raw_rewards.sum(axis=0)
            elapsed = time.time() - t_start
            counters = rec.control_counters
            row = {
                "episode": episode, "global_step": global_step, "wall_time_s": elapsed,
                "omega_id": omega.omega_id, "block": omega.block, "k": omega.k,
                "return_mean": float(G.mean()), "return_min": float(G.min()), "return_max": float(G.max()),
                "train_reward_mean": float(rec.train_rewards.sum(axis=0).mean()),
                **row_fair,
                **row_intra,
                **row_suff,
                **{k: pid_stats.get(k, np.nan) for k in ("lambda_fair", "C_fair_ema", "pid_error",
                                                          "pid_integral", "pid_derivative")},
                "risk_events": rec.risk_summary.get("risk_events", 0),
                "veh_red_runs": rec.risk_summary.get("veh_red_runs", 0),
                "risk_vehicle_slowdowns": rec.risk_summary.get("risk_vehicle_slowdowns", 0),
                "teleported_total": rec.sim_metrics.get("teleported_total", 0.0),
                "departed_total": rec.sim_metrics.get("departed_total", 0.0),
                "arrived_total": rec.sim_metrics.get("arrived_total", 0.0),
                "forced_advances": sum(c["forced_advances"] for c in counters.values()),
                "ignored_requests": sum(c["ignored_requests"] for c in counters.values()),
                "reward_norm_std": reward_norm.get("reward_norm_std", 1.0),
                **adv_stats,
                **ppo_stats,
            }
            log_w.writerow(row)
            log_f.flush()
            for i, a in enumerate(env.agent_ids):
                agent_w.writerow({"episode": episode, "omega_id": omega.omega_id, "agent": a,
                                  "return": float(G[i]), "gap": "" if gaps is None else float(gaps[i])})
            agent_f.flush()
            print(
                f"[{name}] ep={episode:4d} step={global_step:7d}/{C.TOTAL_STEPS} omega={omega.omega_id:3d}"
                f"({omega.block}) G={G.mean():+.0f} Tinter={row_fair['T_inter']:.4f} "
                f"lam={pid_stats.get('lambda_fair', 0.0):.3f} Tintra={row_intra['T_intra']:.4f} "
                f"lamI={row_intra['lambda_intra']:.3f} suff={row_suff['suff_cost']:.3f} lamS={row_suff['lambda_suff']:.3f} viol={row['risk_events']} rlr={row['veh_red_runs']} "
                f"tel={row['teleported_total']:.0f} H={ppo_stats['entropy']:.3f} t={elapsed:.0f}s",
                flush=True,
            )

            if episode % C.SAVE_CKPT_EVERY_N == 0:
                save_checkpoint(os.path.join(ckpt_dir, f"ep_{episode:04d}.pt"), kind, actor, critic, env,
                                episode, global_step, pid, pid_intra=pid_intra, extra=suff_extra())

            if conv_w is not None and episode % C.CONV_EVAL_EVERY_N == 0:
                actor.eval()
                for o in conv_omegas:
                    crec = run_episode(env, actor, o, device, deterministic=C.EVAL_DETERMINISTIC)
                    conv_w.writerow({
                        "episode": episode, "global_step": global_step, "omega_id": o.omega_id,
                        "block": o.block, "k": o.k, "network_return": float(crec.raw_rewards.sum()),
                        "deterministic": int(C.EVAL_DETERMINISTIC),
                    })
                conv_f.flush()
                actor.train()
                save_checkpoint(os.path.join(ckpt_dir, f"conv_ep_{episode:04d}.pt"), kind, actor, critic, env,
                                episode, global_step, pid, pid_intra=pid_intra, extra=suff_extra())

        save_checkpoint(os.path.join(ckpt_dir, "final.pt"), kind, actor, critic, env, episode, global_step, pid, pid_intra=pid_intra, extra=suff_extra())
    finally:
        run_cfg.update({
            "end_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "wall_time_s": time.time() - t_start,
            "episodes": episode,
            "global_steps": global_step,
        })
        write_run_config(cfg_path, run_cfg)
        log_f.close()
        agent_f.close()
        if conv_f is not None:
            conv_f.close()
        env.close()
    print(f"[{name}] done: {episode} episodes, {global_step} steps, {(time.time() - t_start) / 60:.1f} min")
    return ckpt_dir


def main():
    train("marl")


if __name__ == "__main__":
    main()
