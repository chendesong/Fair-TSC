"""
Fair-TSC global configuration (paper: code_reference.tex; change list Sec. 1).

Every value can be overridden with a FAIR_TSC_* environment variable so the
CPU server runs can be scripted without editing this file.

Removed relative to the previous version (change list 1.6-1.8, 2.1-2.3):
intra-intersection fairness and phase-service intervals, alpha,
T_inter_0 / T_intra_0 normalisation, eps_ell, eps_T, the V_UE / V_NC
reference critic, synthetic demand levels.
"""

import math
import os
import time


def _env_bool(name: str, default: str) -> bool:
    return os.environ.get(name, default).lower() not in {"0", "false", "no", "off"}


def _env_float_or_none(name: str):
    raw = os.environ.get(name, "").strip()
    return None if raw == "" else float(raw)


# ── Paths ────────────────────────────────────────────────────────────
if os.environ.get("FAIR_TSC_BASE_DIR"):
    BASE_DIR = os.environ["FAIR_TSC_BASE_DIR"]
elif os.name == "nt":
    BASE_DIR = "C:/Users/ucemdc3/PycharmProjects/sumo-rl"
else:
    BASE_DIR = os.path.expanduser("~/sumo-rl")


# ── Network and real demand (change list 1.19) ───────────────────────
# Only the real NYC 28x7 blocks are used.  Each omega = (block, k) is one
# route file; k is both the 2/3 thinning seed and the SUMO seed.
NET_FILE = os.environ.get(
    "FAIR_TSC_NET_FILE",
    os.path.join(BASE_DIR, "nets/4x4grid/4x4_ped_yellow.net.xml"),
)
MANIFEST = os.environ.get(
    "FAIR_TSC_MANIFEST",
    os.path.join(BASE_DIR, "nets/4x4grid/real_split/manifest.csv"),
)
SCENARIO_TAG = os.environ.get("FAIR_TSC_SCENARIO_TAG", "4x4_nyc_real")


# ── Training mode switches (change list 1.17) ────────────────────────
# FAIRNESS_TYPE
#   none            : pure MAPPO (efficiency only, same cyclic control)
#   sacrifice_theil : Fair-TSC (Theil of sacrifice gaps + PID constraint)
#   abs_queue       : absolute fairness (FairSignal-style reward term
#                     -sigma * sum_l q_l^2)
#   minimax         : worst intersection, cost = max_i mean queue_i, PID
FAIRNESS_TYPE = os.environ.get("FAIR_TSC_FAIRNESS_TYPE", "sacrifice_theil").lower()
#   jain            : equal outcome, cost = 1 - Jain index of the intersections' mean person queue, PID
#   wait_sq         : individual waits (first come first served proxy), reward term
#                     -WAIT_SQ_SIGMA * sum over waiting vehicles and pedestrians of (wait / WAIT_SQ_REF)^2
#   prior_sq        : prioritarian at SCALE inter / phase, reward term -SHAPE_COEF * sum over units of (person queue)^2
#                     (SCALE person = wait_sq)
#   util_wait       : utilitarian on waiting time, the reward is replaced by -SHAPE_COEF * (SCALE person: sum of the
#                     individual waiting times; SCALE phase: sum over the phases of the mean waiting time per waiting person)
_FAIRNESS_TYPES = {"none", "sacrifice_theil", "abs_queue", "minimax", "sufficiency", "proportional", "jain", "wait_sq",
                   "sacrifice_onesided", "prior_sq", "util_wait", "grid"}
# grid (12-16, replaces prior_sq / util_wait and the MAPPO-relative targets for the scale comparison):
#   training reward of intersection i = -(person queue_i) - SHAPE_COEF * P_i(t), no reference policy involved.
#   Intersection and phase scale compare the person queue q; person scale compares the individual waiting time w.
#   GRID_ISM   inter                         phase (NS, EW, PED of intersection i)   person (waiting at intersection i)
#   prior      q_i^2                         sum_p q_ip^2                            sum w^2
#   suff       [q_i - GRID_LINE_INTER]_+     sum_p [q_ip - GRID_LINE_PHASE]_+        sum [w - line]_+ / line (SUFF_PED_LINE, SUFF_VEH_LINE)
#   equal      1 - Jain(mean q so far of     1 - Jain(mean q so far of the 3         1 - Jain(w of everyone waiting in the
#              the 16 intersections)         phases)                                 network now)
#   maxmin     max_i mean q_i so far         max_p mean q_ip so far                  longest w in the network now
#   util       (= pure MAPPO)                (= pure MAPPO)                          sum w, replaces the queue reward
#   Network-wide terms (equal / maxmin at inter and person scale) are charged to every intersection alike.
GRID_ISM = os.environ.get("FAIR_TSC_GRID_ISM", "prior").lower()
# objsq (12-18, choosing the fairness object): the same squared waiting time at all three scales,
#   inter  n_i * (mean wait of intersection i)^2 = s1_i^2 / n_i
#   phase  sum_p n_ip * (mean wait of phase p)^2 = sum_p s1_ip^2 / n_ip
#   person sum of w^2 over everyone waiting at i (same as prior / person)
# n = vehicles and pedestrians waiting (each counts 1), s1 = sum of their current waits.  One coefficient for all three.
# Vehicle-only terms (12-19, for baselines whose source papers penalise vehicles only), SCALE = veh:
#   maxmin veh : longest vehicle wait in the network now (charged to every intersection)
#   equal  veh : 1 - Jain(waiting time of every waiting vehicle in the network now)
#   thresh veh : 1[longest vehicle wait at intersection i >= GRID_THRESH]  (VF-MAPPO's cost, th = 120 s in the paper)
#   thresh person : the same with the longest wait of vehicles and pedestrians at intersection i
# Added 12-19 (comparison table):
#   ptot person : proportional fairness on the service rate 1 / (total wait) (12-25): P = sum over everyone waiting at i of the increment over the last
#                 step of log(1 + w / GRID_TAU), so one person's penalties add up to log(1 + total wait / GRID_TAU), concave in the
#                 total wait.  (The per-step version "prop", sum of log(1 + w / GRID_TAU) at every step, was removed on 12-26.)
#   sen  person : Sen welfare (rank-weighted sum), P = (sum of w at i) * (1 + Gini of all waiting times in the network now);
#                 replaces the queue reward like util
#   sac  inter  : bounded sacrifice, P = [(mean q_i so far - mean q_i^NC so far) / max(mean q_i^NC so far, 1) - GRID_SAC_TOL]_+,
#                 q^NC from the pi_NC record of the same omega (needs FAIR_TSC_NC_DIR)
# Base reward of the grid runs (12-21): queue = -(person queue) (default); wait = -GRID_BASE_COEF * sum of the individual
# waiting times (the linear-wait reward), to which the fairness term is added.  Not used by util and sen (they replace the base).
# Weight of one vehicle in the person-scale waiting-time terms (12-24): 1.0 = a vehicle counts as one person (runs before 12-24);
# PSI_OCC (1.5) = a vehicle counts as its occupants, as in the queue reward.  Applies to the sums over waiting vehicles and
# pedestrians (count, sum, sum of squares, log term, excess over the sufficiency line) and to Jain / Gini (weighted); not to the longest wait.
# Bounded sacrifice (sac): what is compared with pi_NC at each intersection (12-24).  queue = person queue (before 12-24);
# wait = sum of the current waiting times of everyone waiting there (wait_s1, vehicles weighted by WAIT_VEH_W), the same
# quantity as the linear-wait reward; the pi_NC values come from <NC_DIR>/eval/steps.
GRID_SAC_BASIS = os.environ.get("FAIR_TSC_GRID_SAC_BASIS", "queue").lower()
if GRID_SAC_BASIS not in {"queue", "wait"}:
    raise ValueError("FAIR_TSC_GRID_SAC_BASIS must be queue or wait")
WAIT_VEH_W = float(os.environ.get("FAIR_TSC_WAIT_VEH_W", "1.0"))
GRID_BASE = os.environ.get("FAIR_TSC_GRID_BASE", "queue").lower()
GRID_BASE_COEF = float(os.environ.get("FAIR_TSC_GRID_BASE_COEF", "0.0"))
if GRID_BASE not in {"queue", "wait"} or (GRID_BASE == "wait" and GRID_BASE_COEF <= 0.0):
    raise ValueError("FAIR_TSC_GRID_BASE must be queue or wait; wait needs FAIR_TSC_GRID_BASE_COEF > 0")
# senq (12-29): Sen on the linear base: (person queue) x (1 + Gini of the waiting times); replaces the queue reward, coefficient 1.
if GRID_ISM not in {"util", "prior", "suff", "equal", "maxmin", "objsq", "thresh", "ptot", "sen", "senq", "sac", "fit"}:
    raise ValueError("FAIR_TSC_GRID_ISM must be util, prior, suff, equal, maxmin, objsq, thresh, ptot, sen, senq, sac or fit")
# fit person : the reward of FIT (Chen, Zhang, Feng, Zhu, IEEE HPCC 2021, Eq. 2-3), it replaces the reward:
#   r_i = - sum over the incoming lanes l of intersection i of Q_l(t) / (L_l(t) + delta),
#   L_l(t) = (1 - 1/W) L_l(t-1) + (1/W) * (number that passed on l during the step)      W in {1, 10, 50, 100} in the paper (Fig. 7)
#   Here the 4 crosswalks count as lanes too (Q = waiting pedestrians, passed = those who started to cross); the paper has vehicles only.
#   delta: "a negligible positive number" in the paper, no value given.
FIT_W = float(os.environ.get("FAIR_TSC_FIT_W", "10"))
FIT_DELTA = float(os.environ.get("FAIR_TSC_FIT_DELTA", "0.01"))
GRID_TAU = float(os.environ.get("FAIR_TSC_GRID_TAU", "5.0"))
GRID_SAC_TOL = float(os.environ.get("FAIR_TSC_GRID_SAC_TOL", "0.1"))
GRID_THRESH = float(os.environ.get("FAIR_TSC_GRID_THRESH", "120.0"))
# VF-MAPPO (Liu et al., IEEE T-ITS 26(4), 2025) as a constraint on top of the reward of the run (12-24):
#   cost c_i(t) = 1[longest vehicle waiting time at intersection i >= VF_TH]           (Eq. 4, vehicles only)
#   constraint  mean discounted cost-to-go <= VF_HC                                     (Eq. 5-6, gamma 0.99 per 10 s)
#   actor advantage = A_R - lambda * A_C, both standardised, A_C by GAE from a cost critic (authors' code, r_mappo.py)
#   lambda <- max(0, lambda + VF_LAM_LR * (mean cost-to-go - VF_HC)), VF_LAM_STEPS times per episode   (Eq. 10; E = 5 epochs)
# Table III / VI of the paper: th = 120 s, H_C = 0.5, lambda_0 = 0.78, alpha_lambda = 1e-3.
# The paper's step is 10 s: with a step of DELTA_TIME the cost of a step is weighted DELTA_TIME / 10.
VF = _env_bool("FAIR_TSC_VF", "0")
VF_TH = float(os.environ.get("FAIR_TSC_VF_TH", "120.0"))
VF_HC = float(os.environ.get("FAIR_TSC_VF_HC", "0.5"))
VF_LAM0 = float(os.environ.get("FAIR_TSC_VF_LAM0", "0.78"))
VF_LAM_LR = float(os.environ.get("FAIR_TSC_VF_LAM_LR", "1e-3"))
VF_LAM_STEPS = int(os.environ.get("FAIR_TSC_VF_LAM_STEPS", "5"))
# 1 = the authors' code (r_mappo.py train(): self.lamda_lagr = 0.78 at the start of every update): lambda does not carry over
VF_LAM_RESET = _env_bool("FAIR_TSC_VF_LAM_RESET", "0")
GRID_LINE_INTER = float(os.environ.get("FAIR_TSC_GRID_LINE_INTER", "20.0"))
GRID_LINE_PHASE = float(os.environ.get("FAIR_TSC_GRID_LINE_PHASE", "8.0"))
if FAIRNESS_TYPE not in _FAIRNESS_TYPES:
    raise ValueError(f"FAIR_TSC_FAIRNESS_TYPE must be one of: {sorted(_FAIRNESS_TYPES)}")
# sufficiency (12-14): waiting above a line is the cost, per intersection and step
#   [w_ped_max - SUFF_PED_LINE]_+ / SUFF_PED_LINE + [w_veh_max - SUFF_VEH_LINE]_+ / SUFF_VEH_LINE
#   (a line of 0 switches that term off); mean over intersections and steps <= FAIR_TSC_C_TARGET.
#   Pedestrians 40 s: HCM pedestrian LOS E (high likelihood of non-compliance); vehicles 90 s: one cycle.
# proportional (12-14): training reward of intersection i becomes -log(1 + person queue_i).
SUFF_PED_LINE = float(os.environ.get("FAIR_TSC_SUFF_PED_LINE", "40.0"))
SUFF_VEH_LINE = float(os.environ.get("FAIR_TSC_SUFF_VEH_LINE", "90.0"))
# Native line (12-15): the pedestrian line follows each intersection's own waiting under pi_NC in the same scenario,
#   line_i = SUFF_PED_LINE * n_i / mean_j n_j,  n_i = 90th percentile over the episode of the longest pedestrian wait
#   at intersection i under pi_NC, clipped to SUFF_PED_LINE * [SUFF_NATIVE_MIN, SUFF_NATIVE_MAX].
#   The network average of the line stays near SUFF_PED_LINE.  Needs FAIR_TSC_NC_DIR with eval/steps records.
# SUFF_REWARD (12-16): the excess over the line goes straight into the reward, no PID and no reference policy:
#   reward_i = -(person queue_i) - SHAPE_COEF * e_i(t),  e_i(t) as above (longest wait over the line, fixed or native).
SUFF_REWARD = os.environ.get("FAIR_TSC_SUFF_REWARD", "0") == "1"
SUFF_NATIVE = os.environ.get("FAIR_TSC_SUFF_NATIVE", "0") == "1"
# What the native line follows: ped_wait_max (the intersection's longest pedestrian wait under pi_NC) or
# ped_queue (12-16: how many pedestrians wait there under pi_NC; more people waiting -> longer line).
SUFF_NATIVE_KEY = os.environ.get("FAIR_TSC_SUFF_NATIVE_KEY", "ped_wait_max")
if SUFF_NATIVE_KEY not in {"ped_wait_max", "ped_queue"}:
    raise ValueError("FAIR_TSC_SUFF_NATIVE_KEY must be ped_wait_max or ped_queue")
# Per person (12-16): the cost counts every waiting pedestrian and vehicle above the line,
#   e_i(t) = sum over waiting pedestrians of [w - line_i]_+ / line_i + sum over waiting vehicles of [w - SUFF_VEH_LINE]_+ / SUFF_VEH_LINE,
#   instead of only the longest wait at the intersection.  Works with a fixed or a native pedestrian line.
SUFF_PERSON = os.environ.get("FAIR_TSC_SUFF_PERSON", "0") == "1"
# Scale grid (12-16): the unit a fairness notion compares, for sufficiency / jain / minimax / prior_sq / util_wait.
#   inter  : the 16 intersections (one number per intersection)
#   phase  : the 3 phases (NS, EW, PED) of the same intersection
#   person : every waiting vehicle and pedestrian
# sufficiency  phase : [longest ped wait - line]_+ / line + sum over NS, EW of [longest vehicle wait of the phase - line]_+ / line
# jain         phase : mean_i (1 - Jain of the 3 phases' waiting time per person);  person : 1 - Jain of all individual
#                      waiting times, pooled over the network and the steps
# minimax      phase : mean_i max_p (waiting time per person of phase p);  person : mean over steps of the longest
#                      individual wait in the network, charged to the intersection that holds it
SCALE = os.environ.get("FAIR_TSC_SCALE", "inter").lower()
if SCALE not in {"inter", "phase", "person", "veh"}:
    raise ValueError("FAIR_TSC_SCALE must be inter, phase, person or veh")
SHAPE_COEF = float(os.environ.get("FAIR_TSC_SHAPE_COEF", "1.0"))
SUFF_NATIVE_MIN = float(os.environ.get("FAIR_TSC_SUFF_NATIVE_MIN", "0.5"))
SUFF_NATIVE_MAX = float(os.environ.get("FAIR_TSC_SUFF_NATIVE_MAX", "1.5"))
# minimax / sufficiency cost and credit are divided by COST_REF (pure MAPPO's value of the same cost),
# so the target is a fraction of MAPPO (for minimax: FAIR_TSC_MINIMAX_C_TARGET).
COST_REF = float(os.environ.get("FAIR_TSC_COST_REF", "1.0"))
# sacrifice_onesided (12-14): only intersections that are worse off than under pi_NC count,
#   cost = mean_i [G_i^NC - G_i]_+ / |G_i^NC|  (relative loss; intersections that gain contribute 0),
#   divided by COST_REF (pure MAPPO's value), <= FAIR_TSC_C_TARGET; per-intersection temporal credit.
#   SAC_TOL > 0 draws a line: only the loss above SAC_TOL counts, [loss_i - SAC_TOL]_+ (0.1 = 10% worse than pi_NC).
SAC_TOL = float(os.environ.get("FAIR_TSC_SAC_TOL", "0.0"))
# The main fairness constraint is switched on after this many episodes (0 = from the start); before that the
# cost is only logged.  For costs measured against a trained reference, which are very large for an untrained policy.
FAIR_START_EP = int(os.environ.get("FAIR_TSC_FAIR_START_EP", "0"))
# Warm start: load actor and critic from this checkpoint and continue its episode / step count
# (TOTAL_STEPS stays the total budget).  Optimisers and PID multipliers start fresh.
INIT_CKPT = os.environ.get("FAIR_TSC_INIT_CKPT", "")
# Sufficiency as a second constraint next to another FAIRNESS_TYPE (12-14, e.g. sacrifice_theil between
# intersections + sufficiency within each intersection): own PID multiplier, per-intersection credit,
# cost / SUFF_COST_REF <= SUFF_C_TARGET.
SUFF_EXTRA = os.environ.get("FAIR_TSC_SUFF_EXTRA", "0") == "1"
SUFF_COST_REF = float(os.environ.get("FAIR_TSC_SUFF_COST_REF", "1.0"))
SUFF_C_TARGET = float(os.environ.get("FAIR_TSC_SUFF_C_TARGET", "0.74"))
# CREDIT: temporal = Gamma(t) (paper Eq. fair_step), same for every agent;
# none = charge the whole episode cost to every step (A - lambda * C_fair);
# per_agent = each intersection's positive Theil term [(x_i/mu) ln(x_i/mu)]_+,
# charged to all of its steps (only intersections above the mean sacrifice pay).
CREDIT = os.environ.get("FAIR_TSC_CREDIT", "temporal").lower()
if CREDIT not in {"temporal", "none", "per_agent"}:
    raise ValueError("FAIR_TSC_CREDIT must be one of: temporal, none, per_agent")
# LAMBDA: pid = PID-Lagrangian (paper Eq. pid_lambda); fixed = FIXED_LAMBDA.
LAMBDA_MODE = os.environ.get("FAIR_TSC_LAMBDA", "pid").lower()
if LAMBDA_MODE not in {"pid", "fixed"}:
    raise ValueError("FAIR_TSC_LAMBDA must be one of: pid, fixed")
# Provisional defaults (recorded in the change list, Sec. 10; recalibrate
# once pure MAPPO / Fair-TSC runs exist):
#   FIXED_LAMBDA    E3 no-PID ablation; replace by the mean late-training
#                   lambda of the Fair-TSC PID runs
#   ABS_QUEUE_SIGMA E2 absolute fairness weight, sized so the squared-queue
#                   term is roughly 10-20 % of the person-queue reward
FIXED_LAMBDA = float(os.environ.get("FAIR_TSC_FIXED_LAMBDA", "1.0"))
ABS_QUEUE_SIGMA = float(os.environ.get("FAIR_TSC_ABS_QUEUE_SIGMA", "0.05"))
WAIT_SQ_SIGMA = float(os.environ.get("FAIR_TSC_WAIT_SQ_SIGMA", "1.0"))
WAIT_SQ_REF = float(os.environ.get("FAIR_TSC_WAIT_SQ_REF", "60.0"))

SEED = int(os.environ.get("FAIR_TSC_SEED", "24"))   # training-run seed (not omega)

_TS = time.strftime("%Y%m%d_%H%M")
RUN_TAG = os.environ.get("FAIR_TSC_RUN_TAG", "").strip()
_RUN_TAG_PART = f"_{RUN_TAG}" if RUN_TAG else ""
OUTPUT_ROOT = os.environ.get("FAIR_TSC_OUTPUT_ROOT", os.path.join(BASE_DIR, "outputs"))
CKPT_ROOT = os.environ.get("FAIR_TSC_CKPT_ROOT", os.path.join(BASE_DIR, "checkpoints"))


def run_name(method: str) -> str:
    return f"{method}_{SCENARIO_TAG}_s{SEED}{_RUN_TAG_PART}_{_TS}"


# ── SUMO simulation and signal timing (paper Table params) ───────────
NUM_SECONDS = int(os.environ.get("FAIR_TSC_NUM_SECONDS", "3600"))      # T_ep
DELTA_TIME = int(os.environ.get("FAIR_TSC_DELTA_TIME", "5"))           # Delta t (10 before 12-12)
YELLOW_TIME = int(os.environ.get("FAIR_TSC_YELLOW_TIME", "5"))         # y
MIN_GREEN = int(os.environ.get("FAIR_TSC_MIN_GREEN", "5"))             # g_min
PED_MIN_GREEN = int(os.environ.get("FAIR_TSC_PED_MIN_GREEN", "15"))    # g_p,min
CYCLE_LENGTH = int(os.environ.get("FAIR_TSC_CYCLE_LENGTH", "90"))      # T_cyc
# cyclic = paper control (hold/advance); acyclic = legacy phase selection
CONTROL_MODE = os.environ.get("FAIR_TSC_CONTROL_MODE", "cyclic").lower()
if CONTROL_MODE not in {"cyclic", "acyclic"}:
    raise ValueError("FAIR_TSC_CONTROL_MODE must be cyclic or acyclic")
TIME_TO_TELEPORT = int(os.environ.get("FAIR_TSC_TIME_TO_TELEPORT", "600"))
# Warm-up (12-12): before every episode the network is filled for WARMUP_SECONDS
# under a fixed-time plan (WARMUP_GREEN_NS / _EW s green, PED the rest), not
# recorded or learned; the episode (NUM_SECONDS, the control window) starts after it.
WARMUP_SECONDS = int(os.environ.get("FAIR_TSC_WARMUP_SECONDS", "0"))
WARMUP_GREEN_NS = int(os.environ.get("FAIR_TSC_WARMUP_GREEN_NS", "30"))
WARMUP_GREEN_EW = int(os.environ.get("FAIR_TSC_WARMUP_GREEN_EW", "25"))
USE_GUI = False
LIBSUMO = True
STEPS_PER_EPISODE = NUM_SECONDS // DELTA_TIME                          # N_step
if CONTROL_MODE == "cyclic":
    if CYCLE_LENGTH % DELTA_TIME != 0 or NUM_SECONDS % CYCLE_LENGTH != 0:
        raise ValueError("T_cyc must divide T_ep and be a multiple of delta_time")
    STEPS_PER_CYCLE = CYCLE_LENGTH // DELTA_TIME                       # |K_m|
    if WARMUP_SECONDS % CYCLE_LENGTH != 0:
        raise ValueError("FAIR_TSC_WARMUP_SECONDS must be a whole number of cycles")
    NUM_CYCLES = NUM_SECONDS // CYCLE_LENGTH                           # M
else:
    STEPS_PER_CYCLE = STEPS_PER_EPISODE
    NUM_CYCLES = 1


# ── Reward (paper Eq. reward; change list 1.13) ──────────────────────
PSI_OCC = float(os.environ.get("FAIR_TSC_PSI_OCC", "1.5"))
# Reward processing used by every learning method (paper Table params)
REWARD_SCALE = 30.0
REWARD_NORMALIZE = _env_bool("FAIR_TSC_REWARD_NORMALIZE", "1")
REWARD_NORM_CENTER = _env_bool("FAIR_TSC_REWARD_NORM_CENTER", "0")
REWARD_NORM_CLIP = float(os.environ.get("FAIR_TSC_REWARD_NORM_CLIP", "10.0"))
REWARD_NORM_EPS = 1e-8


# ── Pedestrian non-compliance (change list 1.22, 2.6) ────────────────
# yang2015_homog  : Yang et al. 2015, model without individual differences
# yang2015_hetero : same paper, model with individual differences (E4)
_VIOL_PRESETS = {
    "yang2015_homog": (51.4, 1.11, 0.079 / 2.0),
    "yang2015_hetero": (math.exp(6.548 / 2.814), 2.814, 0.306 / 2.0),
    "redlen": (51.4, 1.11, 0.0),      # Weibull parameters unused
    "mixed": (51.4, 1.11, 0.0),       # Weibull parameters unused
    "twofeat": (51.4, 1.11, 0.0),     # Weibull parameters unused
    "zhu2021": (51.4, 1.11, 0.0),     # Weibull parameters unused
    "yang2015_joint": (math.exp(6.548 / 2.814), 2.814, 0.0),   # own covariate handling, see VIOL_YANG
    "liu2022": (51.4, 1.11, 0.0),         # own parameters, see VIOL_LIU
    "kohwong2014": (51.4, 1.11, 0.0),     # own parameters, see VIOL_KOH
    "yangsun2013": (51.4, 1.11, 0.0),     # own parameters, see VIOL_YS
}
# 12-29: three violation models with different mechanisms, test only (eval_abc.sh):
#   A  liu2022         waiting time only
#   B  yang2015_joint  crossing on arrival + waiting time + other pedestrians + traffic (the complete model of the paper)
#   C  kohwong2014     traffic gaps
# liu2022 (A): Liu, Alsaleh & Sayed 2022 (Transp. Res. Rec. 2676(6):707-720), Chengdu, 3 crosswalks, 659 pedestrians,
#   302 violations.  Table 4, Weibull accelerated failure time model with random intercepts:
#     P(still waiting after t s) = exp(-exp(-P * mu) * t^P),  mu = intercept + location + b_vol * pedestrian volume (+ person terms).
#   Used here: intercept of study site 1 (5.073), intersection instead of road segment (+0.454), pedestrian volume at the
#   sample mean 37 per 5 min (the value of the paper's worked example).  Left at the reference level (user's choice):
#   gender (male -0.174), phone (+0.486), weekday (-0.328), noon (+0.297), evening (+0.281).
#   Check against the paper: female, site 1, intersection, volume 37 -> S(50 s) = 0.86.
VIOL_LIU = {"shape": 1.778, "intercept": 5.073, "intersection": 0.454, "ped_volume": -0.015, "ped_volume_value": 37.0}
# yangsun2013 (A from 12-30, replaces liu2022 in the tables): Yang & Sun 2013 (Transp. Res. Rec. 2393:117-124), Shanghai,
#   10 crosswalks at 6 intersections, 1,518 observed pedestrians (1,141 crossed on red), red time 129.6 s (SD 28.3).
#   Table 5, Model 5 (observation data only), binary logit of crossing on red:
#     logit P = -2.69 + 0.03 * (red time of the pedestrian signal [s]) + 0.01 * (time to wait until green [s]).
#   Both quantities are known only after the wait.  CONVERSION (ours, not in the paper): every control step the formula is
#   evaluated with the red time elapsed so far and the person's wait so far, and the step probability is
#   (P_now - P_prev) / (1 - P_prev), P_prev = 0 at arrival; at the pedestrian green the cumulative probability of a person
#   then equals the paper's formula at the realised red time and wait.  Mechanism: the signal only (length of the red),
#   not the other pedestrians (B) and not the traffic gaps (C).
VIOL_YS = {"const": -2.69, "red": 0.03, "wait": 0.01}
# kohwong2014 (C): Koh & Wong 2014 (Accid. Anal. Prev. 62:178-185), Singapore, 7 signalised crossings, 291 gaps of
#   pedestrians who crossed on red.  Table 8 (the model the authors recommend):
#     P(accept the gap) = logistic(-3.34 + 0.50 * gap [s] - 1.76 * [the gap follows a vehicle] + 1.52 * [far end]).
#   The model holds for pedestrians who are ready to cross on red.  ASSUMPTION: their share is 18 % of the red arrivals
#   (440 of 2380 in the same data, Koh, Wong & Chandrasekar 2014, Saf. Sci. 70:143-152), drawn once per arrival.
#   Here: one decision per control step; gap = shortest time a moving lead vehicle of a conflicting lane needs to reach
#   the stop line (capped at gap_max, the largest accepted gap observed, 30.7 s); the gap follows a vehicle when a
#   vehicle passed the crosswalk in the last step and the person did not arrive in this step; the crossing is treated
#   as one stage (near end, no far-end term).  Waiting time has no effect in this model.
VIOL_KOH = {"const": -3.34, "gap": 0.50, "after_vehicle": -1.76, "far_end": 1.52, "share": 0.18, "gap_max": 30.7}
# redlen (12-14): Brosseau et al. 2013 (Transp. Res. F 21, Table 4 model 1): the probability that a pedestrian
# violates during a red of length R is logistic(VIOL_RED_B0 + VIOL_RED_B1 * R).  R is the time the crosswalk
# has been red; a person who arrived at red age R0 has violated by red age R with probability
# 1 - (1 - P(R)) / (1 - P(R0)).  Each person draws one uniform per wait and violates when this passes it.
# mixed (12-14): a share VIOL_IMMEDIATE_SHARE of the persons (Li 2013, 13.8 %) intends to cross on arrival,
# the others follow redlen; a person that intends to cross goes only when every conflicting lane's lead
# vehicle is at least VIOL_GAP_S from the stop line (Koh & Wong 2014, 85th percentile rejected gap 6.3 s).
# twofeat (12-20): the two features confirmed on the open Strasbourg data (Zenodo 10.5281/zenodo.13911780, 1259 pedestrians):
#   a person who arrives on red crosses at once with probability p(n), n = pedestrians already waiting at the crosswalk:
#     n = 0: VIOL_TF_P_ALONE;  n >= 1: odds = odds(VIOL_TF_P_GROUP) * VIOL_TF_EXTRA_OR ** (n - 1);
#   otherwise it crosses at a constant rate VIOL_TF_RATE per second of waiting (no rise with the waiting time):
#     P(violated by waiting time t) = p(n) + (1 - p(n)) * (1 - exp(-VIOL_TF_RATE * t)).
#   The same gap rule as mixed (VIOL_GAP_S).  Defaults = the Strasbourg fit.
VIOL_TF_P_ALONE = float(os.environ.get("FAIR_TSC_VIOL_TF_P_ALONE", "0.667"))
VIOL_TF_P_GROUP = float(os.environ.get("FAIR_TSC_VIOL_TF_P_GROUP", "0.26"))
VIOL_TF_EXTRA_OR = float(os.environ.get("FAIR_TSC_VIOL_TF_EXTRA_OR", "0.75"))
VIOL_TF_RATE = float(os.environ.get("FAIR_TSC_VIOL_TF_RATE", "0.0332"))
# following (12-21, same data, analyse_other_features.py): when someone crossed the crosswalk on red in the previous step,
#   an arriving person's odds of crossing at once are multiplied by VIOL_TF_FOLLOW_OR (fit 6.27, 5 s window), and a person
#   already waiting crosses with rate VIOL_TF_FOLLOW_RATE per second for VIOL_TF_FOLLOW_WINDOW seconds (observed 0.181 / s, 3 s).
#   Defaults switch following off.  Violation model 2 (eval_m2.sh): VIOL_TF_RATE = 0, P_ALONE 0.592, P_GROUP 0.182,
#   EXTRA_OR 0.756, FOLLOW_OR 6.27, FOLLOW_RATE 0.181 (joint fit of crossing on arrival with the three features).
VIOL_TF_FOLLOW_OR = float(os.environ.get("FAIR_TSC_VIOL_TF_FOLLOW_OR", "1.0"))
VIOL_TF_FOLLOW_RATE = float(os.environ.get("FAIR_TSC_VIOL_TF_FOLLOW_RATE", "0.0"))
VIOL_TF_FOLLOW_WINDOW = float(os.environ.get("FAIR_TSC_VIOL_TF_FOLLOW_WINDOW", "3.0"))
# zhu2021 (12-22), violation model 3: Zhu, Sze & Bai 2021 (Transp. Res. F 76, doi 10.1016/j.trf.2020.11.001), Hong Kong,
#   6 crosswalks, 6320 pedestrians who arrived on red.  Every coefficient is from Table 3, Model 1 (one random-parameter
#   logit); nothing from another study is added.  A person decides once, on arrival:
#     logit p = const + b_female + b_age + b_companion + b_others * [someone crossed this crosswalk on red in this red]
#               + b_n * (pedestrians waiting on arrival) + b_ttg * (time to green, s) + b_red * (red time, s)
#               + b_lanes * (traffic lanes crossed) + b_vol * (vehicles over the crosswalk per cycle) + b_heavy * (% heavy vehicles)
#   b_female and b_n are normal per person (mean, s.d.), as estimated.  Baggage, children and pedestrian arrival rate
#   were not significant and their coefficients are not reported; they are left out.
#   Person attributes are drawn with the sample shares of Table 2 (fixed by omega seed and person id).
#   Time to green and red time are not known when the person arrives (the policy ends the EW phase during the cycle):
#   the person expects the red of the previous cycle at the same intersection.
#   Traffic volume: unit not stated; Table 1 (per lane per hour) times lanes times the mean cycle gives 27.4 vehicles per cycle
#   against the Table 2 mean 26.7, so it is read as vehicles per cycle.  Heavy vehicles: none in the simulation (0 %).
VIOL_ZHU = {
    "const": -1.390, "female": (-0.405, 0.372), "adolescent": -0.181, "elderly": 0.189, "companion": -0.546,
    "others": 1.392, "n_wait": (-0.379, 0.214), "ttg": 0.072, "red": 0.061, "lanes": -0.803, "volume": -0.025, "heavy": -0.016,
    "share_female": 0.509, "share_adolescent": 0.258, "share_elderly": 0.273, "share_companion": 0.249,
}
VIOL_ZHU_HEAVY_PCT = float(os.environ.get("FAIR_TSC_VIOL_ZHU_HEAVY_PCT", "0.0"))
# 1: the person who decided to cross waits for a gap (VIOL_GAP_S, Koh & Wong 2014, as in models 1 and 2); 0 (default): no rule
# from another study, the person crosses in the step it arrives.
VIOL_ZHU_GAP = _env_bool("FAIR_TSC_VIOL_ZHU_GAP", "0")
# 12-28: 0 = yang2015_joint without the crossing on arrival (nobody crosses at once; every person follows the waiting hazard).  Test variant m5.
VIOL_YANG_ARRIVAL = _env_bool("FAIR_TSC_VIOL_YANG_ARRIVAL", "1")
# yang2015_joint (12-23), violation model 4: Yang, Abdel-Aty, Huan, Peng & Gao 2015 (Accid. Anal. Prev. 82:154-162), Beijing,
#   1181 pedestrians who arrived on red.  The paper's joint model, every coefficient from that paper:
#   (1) Table 2, logit: the person crosses at once on arrival with probability logistic(const + male + age + left
#       + n_wait * others waiting on arrival + n_cross * others crossing on red on arrival + traffic level);
#   (2) Table 4 "with heterogeneity", Weibull with gamma frailty, for the persons who wait:
#       hazard(t) = a * P * t^(P-1) * exp(const + male + age + left + n_wait * . + n_cross * . + flow * veh/lane/min),
#       a ~ gamma, mean 1, variance VIOL_THETA (one draw per person, as in yang2015_hetero).
#   Covariates are those on arrival (as coded in the paper) and stay fixed during the wait.
#   Person attributes with the sample shares (male 51.1 %, young 51.1 %, elderly 9.7 %), fixed by omega seed and person id.
#   Left-turn phase: the network has none (NS, EW, PED), the term is 0.
#   Others crossing on arrival: persons who started to cross this crosswalk on red less than one crossing time ago
#       (crosswalk length / the person's walking speed).
#   Traffic: vehicles over the crosswalk in the last cycle / lanes crossed / cycle in minutes (veh per lane per minute).
#   ASSUMPTION: the paper gives no limits for the low / medium / high traffic levels of the logit; VIOL_YANG_VOL_LOW and
#       VIOL_YANG_VOL_HIGH are the terciles of this quantity at red arrivals under pi_NC (omegas 40-44), not from the paper.
VIOL_YANG = {
    "l_const": -1.951, "l_male": 0.284, "l_young": -0.373, "l_old": 0.058, "l_left": 1.437, "l_n_wait": -0.136,
    "l_n_cross": 0.239, "l_vol_medium": -0.275, "l_vol_high": -0.928,
    "w_const": -6.548, "w_male": 0.090, "w_young": -0.571, "w_old": -0.151, "w_left": 2.069, "w_n_wait": -0.068,
    "w_n_cross": 0.146, "w_flow": -0.306, "w_shape": 2.814,
    "share_male": 0.511, "share_young": 0.511, "share_old": 0.097,
}
VIOL_YANG_VOL_LOW = float(os.environ.get("FAIR_TSC_VIOL_YANG_VOL_LOW", "nan"))
VIOL_YANG_VOL_HIGH = float(os.environ.get("FAIR_TSC_VIOL_YANG_VOL_HIGH", "nan"))
VIOL_YANG_DUMP = os.environ.get("FAIR_TSC_VIOL_YANG_DUMP", "")     # file: per-lane flow of every red arrival (to set the limits)
VIOL_RED_B0 = float(os.environ.get("FAIR_TSC_VIOL_RED_B0", "-5.76"))
VIOL_RED_B1 = float(os.environ.get("FAIR_TSC_VIOL_RED_B1", "0.102"))
# Group size (12-16): the same model has a group-size term (pedestrians waiting together, negative: the more
# people wait, the fewer cross on red).  logit += VIOL_GROUP_B * (g - 1), g = pedestrians waiting at the same
# crosswalk now (1 = alone, the model without the term).  0 switches it off; -0.319 is the value read from the
# Montreal model 1 (to be checked against the table of Brosseau et al. 2013).
VIOL_GROUP_B = float(os.environ.get("FAIR_TSC_VIOL_GROUP_B", "0.0"))
VIOL_IMMEDIATE_SHARE = float(os.environ.get("FAIR_TSC_VIOL_IMMEDIATE_SHARE", "0.138"))
VIOL_GAP_S = float(os.environ.get("FAIR_TSC_VIOL_GAP_S", "6.3"))
# yang2015_hetero (12-14): Table 4 "with heterogeneity": P 2.814, constant -6.548 (eta = exp(6.548 / 2.814)
# = 10.25 s), cross traffic -0.306 per veh/lane/min, gamma frailty with mean 1 and variance theta 6.877.
# Each pedestrian draws a frailty a (fixed per person id and omega seed); its hazard is a times the baseline
# evaluated at its own waiting time, and it violates at most once per wait.
VIOL_THETA = float(os.environ.get("FAIR_TSC_VIOL_THETA", "6.877"))
VIOL_MODEL = os.environ.get("FAIR_TSC_VIOL_MODEL", "yang2015_homog").lower()
if VIOL_MODEL not in _VIOL_PRESETS:
    raise ValueError(f"FAIR_TSC_VIOL_MODEL must be one of {sorted(_VIOL_PRESETS)}")
_eta, _nu, _beta = _VIOL_PRESETS[VIOL_MODEL]
VIOL_ETA_W = float(os.environ.get("FAIR_TSC_VIOL_ETA_W", _eta))      # code: lambda_w
VIOL_NU_W = float(os.environ.get("FAIR_TSC_VIOL_NU_W", _nu))         # code: k_w
VIOL_BETA_F = float(os.environ.get("FAIR_TSC_VIOL_BETA_F", _beta))
# Violations are generated in training and evaluation (change list 1.17).
VIOLATIONS_ENABLED = _env_bool("FAIR_TSC_VIOLATIONS", "1")
# How a pedestrian red-light crossing acts on vehicles (12-13):
#   idm : the lead vehicle of every conflicting lane yields (IDM) for yield_duration_s (before 12-13)
#   prob: only with probability VIOL_CONFLICT_P (share of violators taking a partial gap); else no effect
#   tta : only on lanes whose lead vehicle reaches the stop line within VIOL_CROSS_LANE_S
#         (time to walk across one lane); otherwise the pedestrian used a gap
#   none: no effect on vehicles (violations only counted; charged in the evaluation)
# Violations in the reward (12-28, check of "why not put violations in the reward"): training reward of intersection i is reduced by
# VIOL_REWARD_COEF x (pedestrian violations at i in this step, counted by the violation model active in training).  0 = off.
VIOL_REWARD_COEF = float(os.environ.get("FAIR_TSC_VIOL_REWARD_COEF", "0.0"))
VIOL_VEH_EFFECT = os.environ.get("FAIR_TSC_VIOL_VEH_EFFECT", "idm").lower()
if VIOL_VEH_EFFECT not in {"idm", "prob", "tta", "none"}:
    raise ValueError("FAIR_TSC_VIOL_VEH_EFFECT must be idm, prob, tta or none")
VIOL_CONFLICT_P = float(os.environ.get("FAIR_TSC_VIOL_CONFLICT_P", "0.2"))
VIOL_CROSS_LANE_S = float(os.environ.get("FAIR_TSC_VIOL_CROSS_LANE_S", "2.7"))   # 3.5 m lane / 1.3 m/s
# Vehicle red-light running (12-13), counted next to the pedestrian violations.
# A share VEH_RLR_SHARE of drivers (fixed per vehicle id and omega seed) do not
# stop for yellow and still enter during the first tau s of red, tau ~ Exp(mean
# VEH_RLR_TAU_MEAN) capped at VEH_RLR_TAU_MAX.  Bonneson et al. (TTI 4027-2,
# 2002; TRR 1865, 2004): mean entry 0.7 s after the end of yellow, about 80 %
# within 1.0 s; field average 4.1 red-light runners per 1000 vehicles.
VEH_RLR = _env_bool("FAIR_TSC_VEH_RLR", "0")
VEH_RLR_SHARE = float(os.environ.get("FAIR_TSC_VEH_RLR_SHARE", "0.45"))   # 4.2 runners / 1000 entries under pi_NC (quick test, val)
VEH_RLR_TAU_MEAN = float(os.environ.get("FAIR_TSC_VEH_RLR_TAU_MEAN", "0.7"))
VEH_RLR_TAU_MAX = float(os.environ.get("FAIR_TSC_VEH_RLR_TAU_MAX", "3.0"))
# 12-28: "all" (as before) = these drivers never stop for yellow, so the whole yellow is green for them (lowers their waiting);
# "end" = they obey yellow like the others and keep driving only if still moving (>= VEH_RLR_MIN_SPEED m/s) in the last second
# of yellow or the first tau s of red.  Entry times: Bonneson et al. (TTI 0-4196-2, Fig. 5-1): median < 0.5 s, 98 % within 4 s.
VEH_RLR_YELLOW = os.environ.get("FAIR_TSC_VEH_RLR_YELLOW", "all").lower()
if VEH_RLR_YELLOW not in {"all", "end"}:
    raise ValueError("FAIR_TSC_VEH_RLR_YELLOW must be all or end")
VEH_RLR_MIN_SPEED = float(os.environ.get("FAIR_TSC_VEH_RLR_MIN_SPEED", "3.0"))


# ── Fairness and PID (paper Table params) ────────────────────────────
# Fair-TSC cost scale.  Default: raw T_inter (T_ref = 1, no normalisation).
# Optional (pending, decided from experiment results): relative to pure MAPPO,
#   C_fair = T_inter / T_ref,  Gamma(t) <- Gamma(t) / T_ref,
# T_ref = mean T_inter of pure MAPPO (greedy, all train seeds, 40 train
# omegas), from compute_t_ref.py; then C_tar is relative (e.g. 0.8).
# Give FAIR_TSC_T_REF (number) or FAIR_TSC_T_REF_FILE (t_ref.json).
def _load_t_ref():
    v = os.environ.get("FAIR_TSC_T_REF", "").strip()
    if v:
        return float(v)
    path = os.environ.get("FAIR_TSC_T_REF_FILE", "").strip()
    if path:
        import json
        with open(path, encoding="utf-8") as f:
            return float(json.load(f)["T_ref"])
    return 1.0


T_REF = _load_t_ref()
T_REF_FILE = os.environ.get("FAIR_TSC_T_REF_FILE", "").strip()
# C_tar on the raw T_inter scale; 1.35 locked 12-12 (~0.74 x MAPPO train T_inter at Delta t = 10 s).
FAIR_C_TARGET = float(os.environ.get("FAIR_TSC_C_TARGET", "1.35"))
# C_tar for minimax (persons: max_i mean person queue).  Provisional; set
# below pure MAPPO's value once known.
MINIMAX_C_TARGET = float(os.environ.get("FAIR_TSC_MINIMAX_C_TARGET", "20.0"))
# PID gains locked 12-12: K_P 5, K_I 0.02, K_D 0.1, lambda_max 10, I_max 500.
PID_KP = float(os.environ.get("FAIR_TSC_PID_KP", "5.0"))
PID_KI = float(os.environ.get("FAIR_TSC_PID_KI", "0.02"))
PID_KD = float(os.environ.get("FAIR_TSC_PID_KD", "0.10"))
PID_LAMBDA_MAX = float(os.environ.get("FAIR_TSC_PID_LAMBDA_MAX", "10.0"))
PID_INTEGRAL_MAX = float(os.environ.get("FAIR_TSC_PID_INTEGRAL_MAX", "500.0"))   # K_I * I_max = lambda_max
PID_EMA_BETA = float(os.environ.get("FAIR_TSC_PID_EMA_BETA", "0.9"))
# Intra-intersection fairness (12-12): per intersection, Theil over the phases
# (NS, EW, PED) of the per-person mean wait of queued persons; constraint
# mean_i T_intra_i <= INTRA_C_TARGET with its own PID (same gains) and a
# per-intersection temporal credit.  Works with any FAIRNESS_TYPE (none = intra only).
INTRA_FAIR = _env_bool("FAIR_TSC_INTRA", "0")
# Intra metric over the per-person phase waits W_p of one intersection (12-13):
#   theil : Theil-T over phases (symmetric: a below-mean phase also counts)
#   upper : one-sided Theil, (1/P) sum over phases with W_p > mean of (W_p/mean) ln(W_p/mean)
#   worst : worst phase relative to the mean, max_p W_p / mean - 1
INTRA_METRIC = os.environ.get("FAIR_TSC_INTRA_METRIC", "theil").lower()
if INTRA_METRIC not in {"theil", "upper", "worst"}:
    raise ValueError("FAIR_TSC_INTRA_METRIC must be theil, upper or worst")
# What the intra metric compares across phases (12-13): wait = per-person wait;
# queue = mean queue in persons (vehicles x PSI_OCC, as in the reward).
INTRA_BASIS = os.environ.get("FAIR_TSC_INTRA_BASIS", "wait").lower()
if INTRA_BASIS not in {"wait", "queue"}:
    raise ValueError("FAIR_TSC_INTRA_BASIS must be wait or queue")
INTRA_C_TARGET = float(os.environ.get("FAIR_TSC_INTRA_C_TARGET", "0.10"))   # provisional; set from MAPPO's T_intra
INTRA_LAMBDA_MAX = float(os.environ.get("FAIR_TSC_INTRA_LAMBDA_MAX", str(PID_LAMBDA_MAX)))
INTRA_INTEGRAL_MAX = float(os.environ.get("FAIR_TSC_INTRA_INTEGRAL_MAX", str(INTRA_LAMBDA_MAX / PID_KI)))
# Train omegas: all 40, or only the high-flow (x0 = 1) / low-flow (x0 = 4) column.
TRAIN_FLOW = os.environ.get("FAIR_TSC_TRAIN_FLOW", "all").lower()
if TRAIN_FLOW not in {"all", "high", "low"}:
    raise ValueError("FAIR_TSC_TRAIN_FLOW must be all, high or low")
# eps_delta: sacrifice-gap stabiliser, persons per decision epoch
THEIL_EPS = float(os.environ.get("FAIR_TSC_THEIL_EPS", "1e-6"))

# Non-cooperative reference pi_NC (change list 1.10-1.12, 1.19 steps 2-3)
NC_DIR = os.environ.get("FAIR_TSC_NC_DIR", "").strip()   # dir with per-omega NC records


# ── Training schedule ────────────────────────────────────────────────
TOTAL_STEPS = int(os.environ.get("FAIR_TSC_TOTAL_STEPS", str(300 * 360)))   # 300 episodes
PPO_EPOCHS = 10
MINIBATCH_SIZE = int(os.environ.get("FAIR_TSC_MINIBATCH_SIZE", "1024"))
SAVE_CKPT_EVERY_N = int(os.environ.get("FAIR_TSC_SAVE_CKPT_EVERY_N", "25"))
# IPPO convergence check (change list 1.10): every N episodes evaluate the
# frozen current policy on one fixed train omega per train block.
CONV_EVAL_EVERY_N = int(os.environ.get("FAIR_TSC_CONV_EVAL_EVERY_N", "10"))
CONV_EVAL_K = int(os.environ.get("FAIR_TSC_CONV_EVAL_K", "0"))
# Greedy (argmax) or sampled actions when a frozen policy is run
# (NC records, convergence checks, val/test evaluation).
EVAL_DETERMINISTIC = _env_bool("FAIR_TSC_EVAL_DETERMINISTIC", "1")


# ── Optimisation (paper Table params) ────────────────────────────────
ACTOR_LR = float(os.environ.get("FAIR_TSC_ACTOR_LR", "2e-4"))
CRITIC_LR = float(os.environ.get("FAIR_TSC_CRITIC_LR", "5e-4"))
# Per-step gamma / GAE lambda keep a fixed horizon in seconds: 0.99 / 0.95 per 10 s
# (= 0.995 / 0.975 at Delta t = 5 s).
GAMMA = 0.99 ** (DELTA_TIME / 10.0)
GAE_LAMBDA = 0.95 ** (DELTA_TIME / 10.0)
CLIP_EPS = 0.2
ENTROPY_COEFF = 0.01
VF_COEFF = 0.5
GRAD_CLIP = 0.5


# ── Networks ─────────────────────────────────────────────────────────
ACTOR_HIDDEN = [256, 256]
CRITIC_HIDDEN = [256, 256]
NUM_AGENTS = 16


def snapshot() -> dict:
    """All upper-case settings, for run_config.json (change list 1.21)."""
    return {k: v for k, v in globals().items() if k.isupper() and not k.startswith("_")}
