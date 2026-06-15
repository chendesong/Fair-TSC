"""GPLight-style grouped MARL baseline.

This is a local SUMO/PPO implementation of the core grouped-parameter idea
from GPLight (IJCAI 2023): intersections with similar traffic/topology
features are clustered, and agents in the same group share one policy
network. The reward is the native environment reward; no Fair-TSC fairness
penalty is used.
"""

from __future__ import annotations

import csv
import os
import sys
from typing import Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Categorical

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config as C
from comparison_artifacts import write_green_split_episode, write_train_episode
from evaluate import MetricsCollector, compute_deltas_from_rollout, evaluate_run, load_shared_ue_critic
from networks import SharedCritic
from ppo_core import bootstrap_last_values, ppo_update
from rollout_buffer import RolloutBuffer
from sumo_env import FairTSCEnv

from baselines.coordination_utils import grid_coord


GPLIGHT_NUM_GROUPS = int(os.environ.get("FAIR_TSC_GPLIGHT_GROUPS", "4"))
GPLIGHT_TOPO_WEIGHT = float(os.environ.get("FAIR_TSC_GPLIGHT_TOPO_WEIGHT", "1.0"))
GPLIGHT_TRAFFIC_WEIGHT = float(os.environ.get("FAIR_TSC_GPLIGHT_TRAFFIC_WEIGHT", "1.0"))
GPLIGHT_KMEANS_ITERS = int(os.environ.get("FAIR_TSC_GPLIGHT_KMEANS_ITERS", "12"))


def _mlp(in_dim: int, hidden: List[int], out_dim: int) -> nn.Sequential:
    layers: List[nn.Module] = []
    prev = int(in_dim)
    for h in hidden:
        layers += [nn.Linear(prev, int(h)), nn.Tanh()]
        prev = int(h)
    layers.append(nn.Linear(prev, int(out_dim)))
    return nn.Sequential(*layers)


class GroupedActor(nn.Module):
    """Group-specific actors selected by agent index."""

    def __init__(self, local_obs_dim: int, num_agents: int, action_dim: int, hidden: List[int], num_groups: int):
        super().__init__()
        self.local_obs_dim = int(local_obs_dim)
        self.num_agents = int(num_agents)
        self.action_dim = int(action_dim)
        self.num_groups = max(1, min(int(num_groups), int(num_agents)))
        self.actors = nn.ModuleList(
            [_mlp(self.local_obs_dim, hidden, self.action_dim) for _ in range(self.num_groups)]
        )
        self.register_buffer("agent_to_group", torch.arange(self.num_agents, dtype=torch.long) % self.num_groups)

    def set_group_map(self, group_by_agent_idx: List[int]) -> None:
        if len(group_by_agent_idx) != self.num_agents:
            raise ValueError(f"expected {self.num_agents} group ids, got {len(group_by_agent_idx)}")
        arr = torch.tensor(
            [max(0, min(int(g), self.num_groups - 1)) for g in group_by_agent_idx],
            dtype=torch.long,
            device=self.agent_to_group.device,
        )
        self.agent_to_group.copy_(arr)

    def forward(self, local_obs: torch.Tensor, agent_idx: torch.Tensor) -> Categorical:
        logits = local_obs.new_zeros((local_obs.shape[0], self.action_dim))
        group_idx = self.agent_to_group[agent_idx.long()]
        for g, net in enumerate(self.actors):
            mask = group_idx == g
            if bool(mask.any()):
                logits[mask] = net(local_obs[mask])
        return Categorical(logits=logits)

    @torch.no_grad()
    def act(self, local_obs: torch.Tensor, agent_idx: torch.Tensor, deterministic: bool = False):
        dist = self.forward(local_obs, agent_idx)
        action = dist.probs.argmax(dim=-1) if deterministic else dist.sample()
        return action, dist.log_prob(action)

    def evaluate(self, local_obs: torch.Tensor, agent_idx: torch.Tensor, action: torch.Tensor):
        dist = self.forward(local_obs, agent_idx)
        return dist.log_prob(action), dist.entropy()


def _agent_features(agent_ids: List[str], obs: Dict[str, np.ndarray]) -> np.ndarray:
    coords = {a: grid_coord(a) for a in agent_ids}
    valid_coords = [c for c in coords.values() if c is not None]
    if valid_coords:
        rows = np.asarray([c[0] for c in valid_coords], dtype=np.float32)
        cols = np.asarray([c[1] for c in valid_coords], dtype=np.float32)
        r_min, r_span = float(rows.min()), max(float(rows.max() - rows.min()), 1.0)
        c_min, c_span = float(cols.min()), max(float(cols.max() - cols.min()), 1.0)
    else:
        r_min, r_span, c_min, c_span = 0.0, 1.0, 0.0, 1.0

    feats = []
    n = max(len(agent_ids), 1)
    for i, agent in enumerate(agent_ids):
        c = coords.get(agent)
        if c is None:
            topo = np.asarray([i / max(n - 1, 1), 0.0, 0.0, 0.0], dtype=np.float32)
        else:
            rr = (float(c[0]) - r_min) / r_span
            cc = (float(c[1]) - c_min) / c_span
            center_dist = abs(rr - 0.5) + abs(cc - 0.5)
            boundary = float(rr in (0.0, 1.0) or cc in (0.0, 1.0))
            topo = np.asarray([rr, cc, center_dist, boundary], dtype=np.float32)

        local = np.asarray(obs.get(agent, np.zeros(1, dtype=np.float32)), dtype=np.float32).reshape(-1)
        if local.size:
            traffic = np.asarray(
                [
                    float(np.mean(local)),
                    float(np.std(local)),
                    float(np.max(local)),
                    float(np.sum(np.maximum(local, 0.0)) / max(local.size, 1)),
                ],
                dtype=np.float32,
            )
        else:
            traffic = np.zeros(4, dtype=np.float32)
        feats.append(np.concatenate([GPLIGHT_TOPO_WEIGHT * topo, GPLIGHT_TRAFFIC_WEIGHT * traffic]))

    x = np.stack(feats).astype(np.float32)
    mean = x.mean(axis=0, keepdims=True)
    std = x.std(axis=0, keepdims=True)
    return (x - mean) / np.maximum(std, 1e-6)


def _kmeans(features: np.ndarray, k: int, iters: int) -> np.ndarray:
    n = int(features.shape[0])
    k = max(1, min(int(k), n))
    if k == 1:
        return np.zeros(n, dtype=np.int64)

    order = np.argsort(features[:, 0] + 0.37 * features[:, 1] if features.shape[1] > 1 else features[:, 0])
    seeds = np.linspace(0, n - 1, k).round().astype(int)
    centers = features[order[seeds]].copy()
    labels = np.zeros(n, dtype=np.int64)

    for _ in range(max(1, int(iters))):
        d2 = ((features[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
        labels = np.argmin(d2, axis=1).astype(np.int64)
        for g in range(k):
            mask = labels == g
            if mask.any():
                centers[g] = features[mask].mean(axis=0)
            else:
                farthest = int(np.argmax(np.min(d2, axis=1)))
                centers[g] = features[farthest]
                labels[farthest] = g
    return labels


def compute_group_assignments(agent_ids: List[str], obs: Dict[str, np.ndarray], num_groups: int) -> Dict[str, int]:
    features = _agent_features(agent_ids, obs)
    labels = _kmeans(features, num_groups, GPLIGHT_KMEANS_ITERS)
    return {agent: int(labels[i]) for i, agent in enumerate(agent_ids)}


def _write_group_episode(artifact_dir: Optional[str], agent_ids: List[str], group_map: Dict[str, int], episode: int, seed: int) -> None:
    if not artifact_dir:
        return
    path = os.path.join(artifact_dir, "gplight_group_episode.csv")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    exists = os.path.exists(path) and os.path.getsize(path) > 0
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "seed", "episode", "agent_id", "group"])
        if not exists:
            writer.writeheader()
        for agent in agent_ids:
            writer.writerow(
                {
                    "method": "gplight",
                    "seed": int(seed),
                    "episode": int(episode),
                    "agent_id": agent,
                    "group": int(group_map.get(agent, 0)),
                }
            )


def collect_episode_gplight(
    env,
    actor,
    critic,
    buffer,
    device,
    seed=None,
    episode: int = 0,
    artifact_dir: Optional[str] = None,
    coll: Optional[MetricsCollector] = None,
    rollout: Optional[list] = None,
):
    obs = env.reset(seed=seed)
    group_map = compute_group_assignments(env.agent_ids, obs, actor.num_groups)
    actor.set_group_map([group_map[a] for a in env.agent_ids])
    _write_group_episode(artifact_dir, env.agent_ids, group_map, episode=episode, seed=seed or C.SEED)

    done = False
    ep_R = {a: 0.0 for a in env.agent_ids}

    while not done:
        global_obs = env.get_global_obs(obs)
        local_b = torch.from_numpy(np.stack([obs[a].astype(np.float32) for a in env.agent_ids])).to(device)
        global_b = torch.from_numpy(np.tile(global_obs, (env.num_agents, 1))).to(device)
        idx_b = torch.arange(env.num_agents, device=device)

        with torch.no_grad():
            action, logprob = actor.act(local_b, idx_b)
            value = critic(global_b, idx_b)

        action_dict = {a: int(action[i].item()) for i, a in enumerate(env.agent_ids)}
        next_obs, raw_R, _cp, _cs, done, info = env.step(action_dict)
        raw_vec = np.array([raw_R[a] for a in env.agent_ids], dtype=np.float32)

        for i, agent in enumerate(env.agent_ids):
            buffer.add(
                agent_id=agent,
                local_obs=obs[agent].astype(np.float32),
                global_obs=global_obs,
                action=int(action[i].item()),
                logprob=float(logprob[i].item()),
                reward=float(raw_R[agent]),
                value=float(value[i].item()),
                done=done,
            )
            ep_R[agent] += float(raw_R[agent])

        if coll is not None:
            coll.add(info, mean_reward=float(raw_vec.mean()) if raw_vec.size else 0.0)
        if rollout is not None:
            rollout.append({"global_obs": global_obs, "rewards_array": raw_vec.copy()})
        if next_obs:
            obs = next_obs

    if C.REWARD_NORMALIZE:
        buffer.normalize_rewards(center=C.REWARD_NORM_CENTER, clip=C.REWARD_NORM_CLIP, eps=C.REWARD_NORM_EPS)
    last_v = bootstrap_last_values(critic, env.get_global_obs(obs), env.agent_ids, env.num_agents, device)
    buffer.compute_gae(last_v, gamma=C.GAMMA, gae_lambda=C.GAE_LAMBDA, device=device)
    return ep_R


def train_gplight(
    num_episodes: int = 300,
    seed: Optional[int] = None,
    v_ue=None,
    save_actor: bool = True,
    additional_sumo_cmd: Optional[str] = None,
    artifact_dir: Optional[str] = None,
) -> Dict:
    if seed is None:
        seed = C.SEED
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    env = FairTSCEnv(
        net_file=C.NET_FILE,
        route_file=C.ROUTE_FILE,
        out_csv_name=None,
        num_seconds=C.NUM_SECONDS,
        delta_time=C.DELTA_TIME,
        min_green=C.MIN_GREEN,
        additional_sumo_cmd=additional_sumo_cmd,
    )
    try:
        initial_obs = env.reset(seed=seed)
        num_groups = max(1, min(GPLIGHT_NUM_GROUPS, env.num_agents))
        actor = GroupedActor(env.local_obs_dim, env.num_agents, env.action_dim, C.ACTOR_HIDDEN, num_groups).to(device)
        actor.set_group_map(
            [compute_group_assignments(env.agent_ids, initial_obs, num_groups)[a] for a in env.agent_ids]
        )
        critic = SharedCritic(env.global_obs_dim, env.num_agents, C.CRITIC_HIDDEN).to(device)
        actor_optim = torch.optim.Adam(actor.parameters(), lr=C.ACTOR_LR)
        critic_optim = torch.optim.Adam(critic.parameters(), lr=C.CRITIC_LR)

        for ep in range(num_episodes):
            buf = RolloutBuffer(env.agent_ids, env.num_agents)
            ep_R = collect_episode_gplight(
                env, actor, critic, buf, device, seed=seed + ep, episode=ep + 1, artifact_dir=artifact_dir
            )
            write_train_episode(artifact_dir, "gplight", env, ep + 1, ep_R, seed=seed)
            write_green_split_episode(artifact_dir, "gplight", env, ep + 1, stage="train", seed=seed)
            if v_ue is None and ep == 0:
                v_ue = load_shared_ue_critic(env=env, device=device)
            st = ppo_update(
                actor=actor,
                critic=critic,
                actor_optim=actor_optim,
                critic_optim=critic_optim,
                buffer=buf,
                ppo_epochs=C.PPO_EPOCHS,
                minibatch_size=C.MINIBATCH_SIZE,
                clip_eps=C.CLIP_EPS,
                entropy_coeff=C.ENTROPY_COEFF,
                vf_coeff=C.VF_COEFF,
                grad_clip=C.GRAD_CLIP,
            )
            rR = np.array(list(ep_R.values()), dtype=np.float32)
            print(
                f"[GPLight] ep={ep+1:3d}/{num_episodes} groups={num_groups} "
                f"Rbar(raw)={rR.mean():+.1f} ploss={st['policy_loss']:+.4f} H={st['entropy']:.3f}"
            )

        if save_actor:
            out_dir = artifact_dir or os.path.join(C.BASE_DIR, "outputs")
            os.makedirs(out_dir, exist_ok=True)
            torch.save(
                {
                    "actor": actor.state_dict(),
                    "critic": critic.state_dict(),
                    "local_obs_dim": env.local_obs_dim,
                    "global_obs_dim": env.global_obs_dim,
                    "num_agents": env.num_agents,
                    "action_dim": env.action_dim,
                    "num_groups": actor.num_groups,
                    "num_episodes": num_episodes,
                    "seed": seed,
                    "baseline": "gplight_grouped_parameter_sharing",
                },
                os.path.join(out_dir, "gplight_baseline.pt"),
            )

        coll = MetricsCollector()
        buf = RolloutBuffer(env.agent_ids, env.num_agents)
        rollout = []
        collect_episode_gplight(
            env,
            actor,
            critic,
            buf,
            device,
            seed=seed + num_episodes,
            episode=num_episodes + 1,
            artifact_dir=artifact_dir,
            coll=coll,
            rollout=rollout,
        )
        write_green_split_episode(artifact_dir, "gplight", env, num_episodes + 1, stage="eval", seed=seed)
        env_metrics = coll.finalize(env)
        if v_ue is None:
            v_ue = load_shared_ue_critic(env=env, device=device)
        deltas_TN = compute_deltas_from_rollout(rollout, v_ue=v_ue, num_agents=env.num_agents, gamma=C.GAMMA)
        result = evaluate_run(deltas_TN, env_metrics, delta_valid=True)
        print(f"[GPLight eval] {result}")
        return result
    finally:
        env.close()


def main(
    v_ue=None,
    additional_sumo_cmd: Optional[str] = None,
    artifact_dir: Optional[str] = None,
    num_episodes: Optional[int] = None,
    seed: Optional[int] = None,
    **_unused,
):
    return train_gplight(
        num_episodes=300 if num_episodes is None else int(num_episodes),
        seed=seed,
        v_ue=v_ue,
        additional_sumo_cmd=additional_sumo_cmd,
        artifact_dir=artifact_dir,
    )


if __name__ == "__main__":
    main()
