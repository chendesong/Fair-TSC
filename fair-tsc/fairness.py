"""Inter-intersection fairness for Fair-TSC (paper Sec. "Inter-Intersection
Fairness Objective" and "Fairness-Aware MAPPO Optimization").

Sacrifice gaps are computed from realized returns (Monte-Carlo), not from a
reference critic:

    delta_i(t)   = R_i^NC(t; omega_k) - R_i(t)                      (per step)
    bar_delta_i  = [ G_i^NC(omega_k) - G_i^MARL(omega_k) ]_+ / N_step   (Eq. gap)
    T_inter      = Theil-T over bar_delta_i + eps_delta              (Eq. theil)

Temporal credit (Eq. fair_step), cycles m = 1..M synchronised over agents:

    bar_delta_i^(m) = [ sum_{t <= end of cycle m} delta_i(t) ]_+ / N_m
    T^(m)           = Theil(bar_delta^(m)),  T^(0) = 0,  T^(M) = T_inter
    r_m             = T^(m) - T^(m-1)        (may be negative, not clipped)
    Gamma(t)        = T_inter - T^(m(t)-1)   (shared by all agents)

    A_i^fair(t) = A_norm_i(t) - lambda_k * Gamma(t)                  (Eq. fair_credit)

The efficiency advantage is normalised BEFORE the fairness term is
subtracted (change list 1.16); ppo_update() must then run with
normalize_adv=False.

Rewards used here are RAW env rewards (persons, before /REWARD_SCALE and
before reward normalisation), so eps_delta is in persons per epoch.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Mapping, Optional

import numpy as np


# ── Theil index ──────────────────────────────────────────────────────

def theil_t_index(values: np.ndarray, eps: float = 1e-6) -> float:
    """Theil-T of non-negative values with stabiliser eps (eps_delta)."""
    x = np.maximum(np.asarray(values, dtype=np.float64), 0.0) + eps
    if x.size == 0:
        return 0.0
    mean = float(x.mean())
    if mean <= 0.0:
        return 0.0
    ratio = x / mean
    return float(np.mean(ratio * np.log(ratio)))


# ── Sacrifice gaps (Monte-Carlo, change list 1.12) ───────────────────

def sacrifice_gaps(rewards_nc_tn: np.ndarray, rewards_tn: np.ndarray) -> np.ndarray:
    """bar_delta_i = [G_i^NC - G_i^MARL]_+ / N_step from [T, N] raw rewards."""
    nc = np.asarray(rewards_nc_tn, dtype=np.float64)
    mr = np.asarray(rewards_tn, dtype=np.float64)
    if nc.shape != mr.shape:
        raise ValueError(f"NC record shape {nc.shape} != rollout shape {mr.shape}")
    n_step = nc.shape[0]
    return np.maximum(nc.sum(axis=0) - mr.sum(axis=0), 0.0) / float(n_step)


# ── Temporal credit (change list 1.14) ───────────────────────────────

def _prefix_credit(
    per_step_tn: np.ndarray,
    steps_per_cycle: int,
    prefix_cost: Callable[[np.ndarray, int], float],
) -> Dict[str, np.ndarray]:
    """Running cost after every cycle and Gamma(t) = C - C^(m(t)-1)."""
    arr = np.asarray(per_step_tn, dtype=np.float64)
    n_step = arr.shape[0]
    spc = int(steps_per_cycle)
    if spc <= 0 or n_step % spc != 0:
        raise ValueError(f"N_step={n_step} is not a whole number of cycles of {spc} epochs")
    n_cycles = n_step // spc
    csum = np.cumsum(arr, axis=0)                       # [T, N]
    running = np.zeros(n_cycles + 1, dtype=np.float64)  # C^(0) = 0
    for m in range(1, n_cycles + 1):
        n_m = m * spc
        running[m] = prefix_cost(csum[n_m - 1], n_m)
    episode_cost = running[n_cycles]
    r_m = np.diff(running)                              # [M]
    cycle_of_step = np.arange(n_step) // spc            # m(t) - 1
    gamma_t = episode_cost - running[cycle_of_step]     # [T]
    return {
        "running_cost": running,
        "r_m": r_m,
        "gamma_t": gamma_t.astype(np.float32),
        "episode_cost": float(episode_cost),
    }


def sacrifice_theil_credit(
    rewards_nc_tn: np.ndarray,
    rewards_tn: np.ndarray,
    steps_per_cycle: int,
    eps: float,
) -> Dict[str, np.ndarray]:
    """Fair-TSC cost T_inter, per-agent gaps, and temporal credit Gamma(t)."""
    nc = np.asarray(rewards_nc_tn, dtype=np.float64)
    mr = np.asarray(rewards_tn, dtype=np.float64)
    if nc.shape != mr.shape:
        raise ValueError(f"NC record shape {nc.shape} != rollout shape {mr.shape}")
    delta_tn = nc - mr                                  # delta_i(t)

    def cost(prefix_sum: np.ndarray, n_m: int) -> float:
        return theil_t_index(np.maximum(prefix_sum, 0.0) / float(n_m), eps=eps)

    out = _prefix_credit(delta_tn, steps_per_cycle, cost)
    gaps = sacrifice_gaps(nc, mr)
    t_inter = theil_t_index(gaps, eps=eps)
    # T^(M) must equal T_inter (change list 1.14)
    assert np.isclose(out["episode_cost"], t_inter, rtol=1e-9, atol=1e-12), (
        f"running Theil T^(M)={out['episode_cost']} != T_inter={t_inter}"
    )
    out.update({"cost": t_inter, "gaps": gaps, "delta_tn": delta_tn.astype(np.float32)})
    return out


def onesided_sacrifice_credit(rewards_nc_tn: np.ndarray, rewards_tn: np.ndarray,
                              steps_per_cycle: int, tol: float = 0.0) -> Dict[str, np.ndarray]:
    """One-sided sacrifice (12-14): cost = mean_i [G_i^NC - G_i]_+ / |G_i^NC|, the relative loss of the
    intersections that are worse off than under pi_NC; gains are not counted.  gamma_t is the shared prefix
    (temporal) credit, gamma_tn the per-intersection one (used in training: a shared charge of this size does
    not tell the intersections apart and drowns the efficiency advantage)."""
    nc = np.asarray(rewards_nc_tn, dtype=np.float64)
    mr = np.asarray(rewards_tn, dtype=np.float64)
    if nc.shape != mr.shape:
        raise ValueError(f"NC record shape {nc.shape} != rollout shape {mr.shape}")
    n_step = nc.shape[0]
    denom = np.maximum(np.abs(nc.sum(axis=0)) / n_step, 1e-6)       # mean |r_i^NC| per step

    def cost(prefix_sum: np.ndarray, n_m: int) -> float:
        return float(np.mean(np.maximum(prefix_sum - tol * n_m * denom, 0.0) / (n_step * denom)))

    out = _prefix_credit(nc - mr, steps_per_cycle, cost)
    loss = (nc.sum(axis=0) - mr.sum(axis=0)) / (n_step * denom)      # relative loss, negative = gain
    # per-intersection credit (as for sufficiency): the part of intersection i's own cost that arises
    # from the current cycle onward; its mean over intersections is gamma_t
    spc = int(steps_per_cycle)
    csum = np.cumsum(nc - mr, axis=0)
    per_agent = np.maximum(csum[-1] - tol * n_step * denom, 0.0) / (n_step * denom)        # [N]
    before = np.zeros_like(csum)
    for m in range(1, n_step // spc):
        n_m = m * spc
        before[n_m:n_m + spc] = np.maximum(csum[n_m - 1] - tol * n_m * denom, 0.0) / (n_step * denom)
    out.update({"cost": out["episode_cost"], "rel_loss": loss, "per_agent": per_agent,
                "gamma_tn": (per_agent[None, :] - before).astype(np.float32)})
    assert np.isclose(per_agent.mean(), out["episode_cost"], rtol=1e-9, atol=1e-12)
    return out


def minimax_credit(queue_tn: np.ndarray, steps_per_cycle: int) -> Dict[str, np.ndarray]:
    """Minimax cost max_i mean_t queue_i(t) and its prefix (temporal) credit."""
    q = np.asarray(queue_tn, dtype=np.float64)

    def cost(prefix_sum: np.ndarray, n_m: int) -> float:
        return float(np.max(prefix_sum / float(n_m)))

    out = _prefix_credit(q, steps_per_cycle, cost)
    out["cost"] = float(np.max(q.mean(axis=0)))
    assert np.isclose(out["episode_cost"], out["cost"], rtol=1e-9, atol=1e-12)
    out["mean_queue"] = q.mean(axis=0)
    return out


def jain_credit(queue_tn: np.ndarray, steps_per_cycle: int) -> Dict[str, np.ndarray]:
    """Equal outcome: cost = 1 - Jain index of the intersections' mean queue, with its prefix (temporal) credit."""
    q = np.asarray(queue_tn, dtype=np.float64)

    def cost(prefix_sum: np.ndarray, n_m: int) -> float:
        s2 = float(np.sum(prefix_sum ** 2))
        if s2 <= 0.0:
            return 0.0
        return 1.0 - float(np.sum(prefix_sum)) ** 2 / (prefix_sum.size * s2)

    out = _prefix_credit(q, steps_per_cycle, cost)
    out["cost"] = out["episode_cost"]
    out["mean_queue"] = q.mean(axis=0)
    return out


def sufficiency_credit(
    ped_wait_max_tn: np.ndarray,
    veh_wait_max_tn: np.ndarray,
    steps_per_cycle: int,
    ped_line,
    veh_line: float,
) -> Dict[str, np.ndarray]:
    """Sufficientarian cost (12-14): waiting above the line, per intersection and step,
        e_i(t) = [w^p_i(t) - ped_line]_+ / ped_line + [w^v_i(t) - veh_line]_+ / veh_line
    (w = longest wait at the intersection; a line <= 0 switches the term off).
    ped_line may be one number or one line per intersection ([N], all > 0).
    cost = mean over i and t.  Per-intersection temporal credit: the part of the
    intersection's cost that arises from the current cycle onward,
        Gamma_i(t) = (1/T) sum_{s >= first step of cycle m(t)} e_i(s).
    """
    pw = np.asarray(ped_wait_max_tn, dtype=np.float64)
    vw = np.asarray(veh_wait_max_tn, dtype=np.float64)
    pl = np.asarray(ped_line, dtype=np.float64)
    if pl.ndim == 0:
        ped = np.clip(pw - pl, 0.0, None) / pl if pl > 0 else np.zeros_like(pw)
    else:
        if pl.shape != (pw.shape[1],) or not (pl > 0).all():
            raise ValueError("per-intersection ped_line must be [N] and positive")
        ped = np.clip(pw - pl[None, :], 0.0, None) / pl[None, :]
    veh = np.clip(vw - veh_line, 0.0, None) / veh_line if veh_line > 0 else np.zeros_like(vw)
    out = excess_credit(ped + veh, steps_per_cycle)
    out["ped_cost"] = float(ped.mean())
    out["veh_cost"] = float(veh.mean())
    return out


def excess_credit(e_tn: np.ndarray, steps_per_cycle: int) -> Dict[str, np.ndarray]:
    """Cost and per-intersection temporal credit of a per-step, per-intersection excess e_i(t) (see sufficiency_credit)."""
    e = np.asarray(e_tn, dtype=np.float64)
    n_step = e.shape[0]
    spc = int(steps_per_cycle)
    if spc <= 0 or n_step % spc != 0:
        raise ValueError(f"N_step={n_step} is not a whole number of cycles of {spc} epochs")
    csum = np.cumsum(e, axis=0)
    per_agent = csum[-1] / n_step                                   # [N]
    before = np.zeros_like(e)                                       # cost booked before the current cycle
    for m in range(1, n_step // spc):
        before[m * spc:(m + 1) * spc] = csum[m * spc - 1] / n_step
    gamma_tn = per_agent[None, :] - before
    return {
        "cost": float(per_agent.mean()),
        "per_agent": per_agent,
        "gamma_tn": gamma_tn.astype(np.float32),
    }


def phase_sufficiency_excess(ped_wait_max_tn, ph_wait_max_tnp, ped_line, veh_line: float) -> np.ndarray:
    """Sufficiency at phase scale, e_i(t) [T, N]: the pedestrian phase's longest wait over the pedestrian line plus,
    for each vehicle phase (NS, EW), its longest wait over the vehicle line; each relative to its line."""
    pl = np.broadcast_to(np.asarray(ped_line, dtype=np.float64), np.asarray(ped_wait_max_tn).shape[1:])
    e = np.maximum(np.asarray(ped_wait_max_tn, dtype=np.float64) - pl, 0.0) / pl
    if veh_line > 0:
        e = e + (np.maximum(np.asarray(ph_wait_max_tnp, dtype=np.float64)[:, :, :2] - veh_line, 0.0) / veh_line).sum(axis=2)
    return e


def person_jain_credit(wait_n_tn, wait_s1_tn, wait_s2_tn, steps_per_cycle: int) -> Dict[str, np.ndarray]:
    """Equal outcome at person scale: cost = 1 - Jain index of all individual waiting times (every waiting vehicle
    and pedestrian at every step, pooled over the network), with its prefix (temporal) credit."""
    arr = np.stack([np.asarray(x, dtype=np.float64).sum(axis=1) for x in (wait_n_tn, wait_s1_tn, wait_s2_tn)], axis=1)

    def cost(prefix_sum: np.ndarray, n_m: int) -> float:
        n, s1, s2 = prefix_sum
        return 0.0 if n <= 0 or s2 <= 0 else 1.0 - float(s1 ** 2 / (n * s2))

    out = _prefix_credit(arr, steps_per_cycle, cost)
    out["cost"] = out["episode_cost"]
    return out


def person_worst_excess(wait_max_tn) -> np.ndarray:
    """Max-min at person scale, e_i(t) [T, N]: the longest individual wait in the network at step t, booked to the
    intersection that holds it (times N, so the mean over intersections is that longest wait)."""
    w = np.asarray(wait_max_tn, dtype=np.float64)
    e = np.zeros_like(w)
    j = w.argmax(axis=1)
    e[np.arange(w.shape[0]), j] = w.max(axis=1) * w.shape[1]
    return e


def _jain_gap(x: np.ndarray) -> float:
    s2 = float((x ** 2).sum())
    return 0.0 if s2 <= 0.0 else 1.0 - float(x.sum()) ** 2 / (x.size * s2)


def gini(x: np.ndarray) -> float:
    """Gini coefficient of non-negative values (0 = all equal); 0 for fewer than two values or an all-zero input."""
    x = np.sort(np.asarray(x, dtype=np.float64).ravel())
    n, s = x.size, float(x.sum())
    if n < 2 or s <= 0.0:
        return 0.0
    return float(((2.0 * np.arange(1, n + 1) - n - 1.0) * x).sum() / (n * s))


def gini_weighted(x: np.ndarray, w: np.ndarray) -> float:
    """Gini coefficient of non-negative values x with weights w (a value with weight 1.5 counts as 1.5 persons);
    equals gini(x) for equal weights."""
    x, w = np.asarray(x, dtype=np.float64).ravel(), np.asarray(w, dtype=np.float64).ravel()
    if x.size < 2 or float((w * x).sum()) <= 0.0:
        return 0.0
    o = np.argsort(x, kind="stable"); x, w = x[o], w[o]
    s = np.cumsum(w * x)
    return float(1.0 - (w * (s + np.concatenate([[0.0], s[:-1]]))).sum() / (w.sum() * s[-1]))


def C_SAC_BASIS() -> str:
    import config as _C
    return _C.GRID_SAC_BASIS


class GridPenalty:
    """Per-step fairness term P_i(t) [N] of the scale grid (see config, FAIRNESS_TYPE=grid).  No reference policy.
    Call reset() at the start of an episode and step(raw, snap) once per step; raw = -(person queue) [N],
    snap = the detailed intersection snapshot of that step."""

    def __init__(self, ism: str, scale: str, dt: float, psi_occ: float, line_inter: float, line_phase: float,
                 thresh: float = 120.0, sac_tol: float = 0.1):
        if ism == "util" and scale != "person":
            raise ValueError("util at inter / phase scale is pure MAPPO")
        if (ism in {"ptot", "sen", "senq", "fit"} and scale != "person") or (ism == "sac" and scale != "inter"):
            raise ValueError("ptot, sen and fit need scale person; sac needs scale inter")
        self.sac_tol, self.ref = float(sac_tol), None
        self.replace = ism in {"util", "sen", "senq", "fit"}                    # the term replaces the queue reward
        if (scale == "veh" and ism not in {"equal", "maxmin", "thresh"}) or (ism == "thresh" and scale not in {"veh", "person"}):
            raise ValueError("scale veh goes with equal, maxmin or thresh; thresh needs scale veh or person")
        self.thresh = float(thresh)
        self.ism, self.scale, self.dt = ism, scale, float(dt)
        self.w_phase = np.asarray([psi_occ, psi_occ, 1.0])
        self.line = {"inter": float(line_inter), "phase": float(line_phase)}
        self.reset()

    def reset(self) -> None:
        self.n = 0
        self.cum = None
        self.cum_ref = None

    def set_reference(self, nc_queue_tn: np.ndarray) -> None:
        """Person queue under pi_NC for the episode about to run, [T, N] (sac only; kept across reset)."""
        self.ref = np.asarray(nc_queue_tn, dtype=np.float64)

    def step(self, raw: np.ndarray, snap) -> np.ndarray:
        q_i = -np.asarray(raw, dtype=np.float64)
        N = q_i.shape[0]
        ism, scale = self.ism, self.scale
        if ism == "objsq":
            if scale == "person":
                return np.asarray(snap["wait_s2"], dtype=np.float64).copy()
            n, s1 = (np.asarray(snap[k], dtype=np.float64) for k in (("wait_n", "wait_s1") if scale == "inter" else ("ph_wait_n", "ph_wait_s1")))
            v = np.divide(s1 ** 2, n, out=np.zeros_like(s1), where=n > 0)
            return v if scale == "inter" else v.sum(axis=1)
        if scale == "veh":                                       # vehicles only
            vmax = np.asarray(snap["veh_wait_max"], dtype=np.float64)
            if ism == "thresh":
                return (vmax >= self.thresh).astype(np.float64)
            if ism == "maxmin":
                return np.full(N, float(vmax.max()))
            n, s1, s2 = (float(np.sum(snap[k])) for k in ("veh_wait_n", "veh_wait_s1", "veh_wait_s2"))
            return np.full(N, 0.0 if n <= 0 or s2 <= 0 else 1.0 - s1 ** 2 / (n * s2))
        if ism == "sac":
            if self.ref is None or self.n >= self.ref.shape[0]:
                raise RuntimeError("sac needs set_reference() with a pi_NC record covering the episode")
            if C_SAC_BASIS() == "wait":
                q_i = np.asarray(snap["wait_s1"], dtype=np.float64)
            self.cum = q_i.copy() if self.cum is None else self.cum + q_i
            self.cum_ref = self.ref[self.n].copy() if self.cum_ref is None else self.cum_ref + self.ref[self.n]
            self.n += 1
            m, mr = self.cum / self.n, self.cum_ref / self.n
            return np.maximum((m - mr) / np.maximum(mr, 1.0) - self.sac_tol, 0.0)
        if scale == "person":
            if ism == "ptot":                                    # log of the total wait: per-step increment of log(1 + w / tau)
                return np.asarray(snap["wait_dlog"], dtype=np.float64).copy()
            if ism == "fit":
                return np.asarray(snap["fit_pen"], dtype=np.float64).copy()
            if ism == "sen":
                return np.asarray(snap["wait_s1"], dtype=np.float64) * (1.0 + np.asarray(snap["wait_gini"], dtype=np.float64))
            if ism == "senq":                                    # 12-29: Sen on the linear base, person queue x (1 + Gini)
                return q_i * (1.0 + np.asarray(snap["wait_gini"], dtype=np.float64))
            if ism == "thresh":                                  # vehicles and pedestrians: longest wait at i over the threshold
                return (np.asarray(snap["wait_max"], dtype=np.float64) >= self.thresh).astype(np.float64)
            if ism == "util":
                return np.asarray(snap["wait_s1"], dtype=np.float64).copy()
            if ism == "prior":
                return np.asarray(snap["wait_s2"], dtype=np.float64).copy()
            if ism == "suff":
                return np.asarray(snap["ped_over_sum"], dtype=np.float64) + np.asarray(snap["veh_over_sum"], dtype=np.float64)
            if ism == "equal":
                n, s1, s2 = (float(np.sum(snap[k])) for k in ("wait_n", "wait_s1", "wait_s2"))
                return np.full(N, 0.0 if n <= 0 or s2 <= 0 else 1.0 - s1 ** 2 / (n * s2))
            return np.full(N, float(np.max(snap["wait_max"])))
        x = q_i if scale == "inter" else np.asarray(snap["phase_wait_sum"], dtype=np.float64) / self.dt * self.w_phase
        if ism == "prior":
            return x ** 2 if scale == "inter" else (x ** 2).sum(axis=1)
        if ism == "suff":
            e = np.maximum(x - self.line[scale], 0.0)
            return e if scale == "inter" else e.sum(axis=1)
        self.n += 1
        self.cum = x.copy() if self.cum is None else self.cum + x
        m = self.cum / self.n                                    # mean queue so far, [N] or [N, 3]
        if ism == "equal":
            return np.full(N, _jain_gap(m)) if scale == "inter" else np.asarray([_jain_gap(m[i]) for i in range(N)])
        return np.full(N, float(m.max())) if scale == "inter" else m.max(axis=1)


def native_ped_lines(nc_ped_wait_max_tn: np.ndarray, base_line: float, lo: float, hi: float) -> np.ndarray:
    """Pedestrian line per intersection from its waiting under pi_NC (12-15):
        line_i = base_line * n_i / mean_j n_j,  n_i = 90th percentile over steps of the longest wait,
    clipped to base_line * [lo, hi].  All n_i = 0 gives base_line everywhere."""
    n = np.percentile(np.asarray(nc_ped_wait_max_tn, dtype=np.float64), 90, axis=0)
    m = float(n.mean())
    if m <= 0:
        return np.full(n.shape, float(base_line))
    return np.clip(base_line * n / m, base_line * lo, base_line * hi)


# ── Intra-intersection fairness (12-12: phases share one cycle) ──────

def phase_mean_waits(wait_sum_np: np.ndarray, wait_cnt_np: np.ndarray) -> np.ndarray:
    """Per-person wait of each phase: summed waiting time / persons ([..., P]);
    NaN where nobody queued for the phase."""
    s = np.asarray(wait_sum_np, dtype=np.float64)
    c = np.asarray(wait_cnt_np, dtype=np.float64)
    out = np.full(s.shape, np.nan)
    np.divide(s, c, out=out, where=c > 0)
    return out


def phase_values(wait_sum_np: np.ndarray, wait_cnt_np: np.ndarray, basis: str = "wait",
                 psi_occ: float = 1.0) -> np.ndarray:
    """What the intra metric compares across the phases (NS, EW, PED), [..., 3].

    wait : per-person wait, sum / persons (NaN where nobody queued);
    queue: person-weighted queue summed over time (vehicles x psi_occ, as in the
           reward); proportional to the phase's mean queue in persons, so the
           metric (scale-free) sees the phases' waiting burden, not divided by demand.
    """
    if basis == "wait":
        return phase_mean_waits(wait_sum_np, wait_cnt_np)
    if basis == "queue":
        s = np.asarray(wait_sum_np, dtype=np.float64)
        w = np.ones(s.shape[-1], dtype=np.float64)
        w[:2] = float(psi_occ)
        return s * w
    raise ValueError(f"unknown intra basis {basis!r}")


def phase_theil(mean_waits_p: np.ndarray, eps: float = 1e-6) -> float:
    """Theil-T over the phases that had someone waiting (0 if fewer than 2)."""
    w = np.asarray(mean_waits_p, dtype=np.float64)
    w = w[np.isfinite(w)]
    return theil_t_index(w, eps=eps) if w.size >= 2 else 0.0


def phase_intra(mean_waits_p: np.ndarray, eps: float = 1e-6, metric: str = "theil") -> float:
    """Intra-intersection inequality of the per-person phase waits (0 if fewer
    than 2 phases had someone waiting). theil: Theil-T; upper: only phases above
    the mean count (one-sided Theil); worst: max / mean - 1."""
    w = np.asarray(mean_waits_p, dtype=np.float64)
    w = np.maximum(w[np.isfinite(w)], 0.0) + eps
    if metric == "max":                      # max-min at phase scale: the worst phase's value itself (s per person)
        return float(w.max() - eps) if w.size else 0.0
    if w.size < 2:
        return 0.0
    if metric == "jain":                     # equal outcome at phase scale: 1 - Jain index
        return 1.0 - float(w.sum() ** 2 / (w.size * (w ** 2).sum()))
    if metric == "theil":
        return theil_t_index(w - eps, eps=eps)
    r = w / w.mean()
    if metric == "upper":
        return float(np.where(r > 1.0, r * np.log(r), 0.0).sum() / r.size)
    if metric == "worst":
        return float(r.max() - 1.0)
    raise ValueError(f"unknown intra metric {metric!r}")


def intra_theil_credit(
    wait_sum_tnp: np.ndarray,
    wait_cnt_tnp: np.ndarray,
    steps_per_cycle: int,
    eps: float,
    metric: str = "theil",
    basis: str = "wait",
    psi_occ: float = 1.0,
) -> Dict[str, np.ndarray]:
    """Intra-intersection cost and per-agent temporal credit.

    For intersection i and phase p, W_ip = (sum_t queue_ip(t) * Delta t) /
    (persons who queued for p): total waiting time per person of the phase
    (Little's law: the reward's queue summed over time is the waiting time).
    With basis="queue" the phases are compared by sum_t queue_ip(t) * Delta t
    (vehicles x psi_occ) instead, i.e. by mean queue in persons (12-13).
    T_intra_i = metric over phases; cost = mean_i T_intra_i.
    Each intersection is charged only its own term, in time like Gamma(t):
    Gamma_i(t) = T_intra_i - T_intra_i^(m(t)-1), from the prefix over cycles.
    """
    ws = np.asarray(wait_sum_tnp, dtype=np.float64)
    wc = np.asarray(wait_cnt_tnp, dtype=np.float64)
    if ws.shape != wc.shape or ws.ndim != 3:
        raise ValueError(f"phase wait arrays must be [T, N, P], got {ws.shape} and {wc.shape}")
    n_step, n_agent, _ = ws.shape
    spc = int(steps_per_cycle)
    if spc <= 0 or n_step % spc != 0:
        raise ValueError(f"N_step={n_step} is not a whole number of cycles of {spc} epochs")
    n_cycles = n_step // spc
    cs, cc = np.cumsum(ws, axis=0), np.cumsum(wc, axis=0)
    running = np.zeros((n_cycles + 1, n_agent), dtype=np.float64)   # T_i^(0) = 0
    for m in range(1, n_cycles + 1):
        mw = phase_values(cs[m * spc - 1], cc[m * spc - 1], basis, psi_occ)     # [N, P]
        running[m] = [phase_intra(mw[i], eps, metric) for i in range(n_agent)]
    per_agent = running[n_cycles]
    mean_waits = phase_mean_waits(ws.sum(axis=0), wc.sum(axis=0))
    vals = phase_values(ws.sum(axis=0), wc.sum(axis=0), basis, psi_occ)
    direct = np.asarray([phase_intra(vals[i], eps, metric) for i in range(n_agent)])
    assert np.allclose(per_agent, direct, rtol=1e-9, atol=1e-12), "running T_intra^(M) != T_intra"
    cycle_of_step = np.arange(n_step) // spc
    gamma_tn = per_agent[None, :] - running[cycle_of_step]          # [T, N]
    return {
        "cost": float(per_agent.mean()),
        "per_agent": per_agent,
        "mean_waits": mean_waits,                                    # [N, P]
        "gamma_tn": gamma_tn.astype(np.float32),
    }


def per_agent_theil_credit(gaps: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """Positive part of each agent's Theil term; the unclipped terms average to T_inter."""
    x = np.maximum(np.asarray(gaps, dtype=np.float64), 0.0) + eps
    mean = float(x.mean()) if x.size else 0.0
    if mean <= 0.0:
        return np.zeros_like(x)
    ratio = x / mean
    return np.maximum(ratio * np.log(ratio), 0.0)


def intra_credit_per_step(intra: Mapping, mode: str, n_step: int) -> np.ndarray:
    """[n_step, N] intra charge: Gamma_i(t) (temporal) or T_intra_i on every step (none)."""
    if mode == "temporal":
        return np.asarray(intra["gamma_tn"], dtype=np.float32)
    if mode == "none":
        return np.tile(np.asarray(intra["per_agent"], dtype=np.float32), (n_step, 1))
    raise ValueError(f"intra credit supports temporal or none, not {mode}")


def credit_per_step(fair: Mapping, mode: str, n_step: int) -> np.ndarray:
    """Per-step fairness charge: Gamma(t) (temporal), C_fair (none), or a
    [n_step, N] matrix of per-agent charges (per_agent)."""
    if mode == "per_agent":
        if "agent_cost" not in fair:
            raise ValueError("per_agent credit needs fair['agent_cost'] (sacrifice_theil only)")
        c = np.asarray(fair["agent_cost"], dtype=np.float32)
        return np.tile(c, (n_step, 1))
    if mode == "temporal":
        return np.asarray(fair["gamma_t"], dtype=np.float32)
    if mode == "none":
        return np.full(n_step, float(fair["cost"]), dtype=np.float32)
    raise ValueError(f"unknown credit mode {mode}")


# ── Advantage shaping (change list 1.16) ─────────────────────────────

def normalize_advantages(buffer, eps: float = 1e-8) -> Dict[str, float]:
    """Normalise the efficiency advantage over the whole episode batch."""
    adv = buffer.flat["advantage"]
    mean = float(adv.mean().item())
    std = float(adv.std().item())
    buffer.flat["advantage"] = (adv - mean) / (std + eps)
    return {"adv_mean_raw": mean, "adv_std_raw": std}


def apply_fair_credit(buffer, credit_t: np.ndarray, lambda_fair: float) -> None:
    """A_i^fair(t) = A_norm_i(t) - lambda_k * credit(t); credit is [T] (same for
    all agents) or [T, N] (per agent)."""
    import torch

    adv = buffer.flat["advantage"]
    step_idx = buffer.flat["step_idx"]
    credit = torch.as_tensor(np.asarray(credit_t, dtype=np.float32), device=adv.device)
    if credit.ndim == 2:
        charge = credit[step_idx, buffer.flat["agent_idx"]]
    else:
        charge = credit[step_idx]
    buffer.flat["advantage"] = adv - float(lambda_fair) * charge


# ── PID-Lagrangian fairness weight (paper Eq. pid_lambda) ────────────

@dataclass
class PIDFairnessController:
    """PID-Lagrangian (Stooke et al. 2020, Alg. 2) on the EMA-smoothed cost:

        xi_k = bar C_k - C_tar
        I_k  = clip(I_{k-1} + xi_k, 0, I_max)          integral never negative (no wind-down)
        D_k  = max(0, xi_k - xi_{k-1})                 one-sided: reacts to cost increases only
        lambda_k = clip(K_P xi_k + K_I I_k + K_D D_k, 0, lambda_max)
    """

    target: float
    kp: float
    ki: float
    kd: float
    lambda_max: float
    integral_max: float
    ema_beta: float = 0.9
    lambda_value: float = 0.0
    integral: float = 0.0
    prev_error: float = 0.0
    cost_ema: Optional[float] = None

    def update(self, cost: float) -> Dict[str, float]:
        raw_cost = float(cost)
        if self.cost_ema is None:
            self.cost_ema = raw_cost                      # bar C_1 = C_1
        else:
            self.cost_ema = self.ema_beta * self.cost_ema + (1.0 - self.ema_beta) * raw_cost

        error = float(self.cost_ema - self.target)        # xi_k
        self.integral = float(np.clip(self.integral + error, 0.0, self.integral_max))
        derivative = max(0.0, error - self.prev_error)
        self.prev_error = error

        control = self.kp * error + self.ki * self.integral + self.kd * derivative
        self.lambda_value = float(np.clip(control, 0.0, self.lambda_max))
        return self.stats(raw_cost=raw_cost, derivative=derivative)

    def stats(self, raw_cost: Optional[float] = None, derivative: float = 0.0) -> Dict[str, float]:
        return {
            "C_fair_raw": float(0.0 if raw_cost is None else raw_cost),
            "C_fair_ema": float(0.0 if self.cost_ema is None else self.cost_ema),
            "fair_target": float(self.target),
            "pid_error": float(0.0 if self.cost_ema is None else self.cost_ema - self.target),
            "pid_integral": float(self.integral),
            "pid_derivative": float(derivative),
            "lambda_fair": float(self.lambda_value),
        }

    def state_dict(self) -> Dict[str, float]:
        return {
            "lambda_value": self.lambda_value,
            "integral": self.integral,
            "prev_error": self.prev_error,
            "cost_ema": self.cost_ema,
        }

    def load_state_dict(self, state: Mapping[str, float]):
        self.lambda_value = float(state.get("lambda_value", 0.0))
        self.integral = float(state.get("integral", 0.0))
        self.prev_error = float(state.get("prev_error", 0.0))
        cost_ema = state.get("cost_ema", None)
        self.cost_ema = None if cost_ema is None else float(cost_ema)
