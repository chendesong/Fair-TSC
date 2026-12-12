"""Real-demand scenarios omega from nets/4x4grid/real_split/manifest.csv.

omega = (block, k): one NYC 28x7 block (x0, y0) and one thinning/SUMO seed k.
Splits (change list 1.19):
    train  x0 in {1,4}, y0 in {1,5,9,13}, k = 0-4       -> 40 omegas
    val    x0 in {1,4}, y0 = 17,          k = 100-104   -> 10 omegas
    test   x0 in {1,4}, y0 in {21,25},    k = 1000-1007 -> 32 omegas
Left column (x0 = 1) is the high-flow block, right column (x0 = 4) low-flow.
"""

from __future__ import annotations

import csv
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np

import config as C


@dataclass(frozen=True)
class Omega:
    omega_id: int
    split: str
    x0: int
    y0: int
    k: int
    sumo_seed: int
    n_vehicles: int
    route_file: str          # absolute path

    @property
    def block(self) -> str:
        return f"x{self.x0}_y{self.y0}"

    @property
    def flow_level(self) -> str:
        return "high" if self.x0 == 1 else "low"

    @property
    def tag(self) -> str:
        return f"blk_{self.block}_k{self.k}"


def load_manifest(path: Optional[str] = None) -> List[Omega]:
    path = path or C.MANIFEST
    root = os.path.dirname(os.path.abspath(path))
    out: List[Omega] = []
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            route = os.path.normpath(os.path.join(root, row["route_file"]))
            out.append(
                Omega(
                    omega_id=int(row["omega_id"]),
                    split=row["split"].strip(),
                    x0=int(row["x0"]),
                    y0=int(row["y0"]),
                    k=int(row["k"]),
                    sumo_seed=int(row["sumo_seed"]),
                    n_vehicles=int(row["n_vehicles"]),
                    route_file=route,
                )
            )
    ids = [o.omega_id for o in out]
    if len(ids) != len(set(ids)):
        raise ValueError(f"duplicate omega_id in {path}")
    return out


def omegas_for(split: str, manifest: Optional[List[Omega]] = None) -> List[Omega]:
    manifest = manifest if manifest is not None else load_manifest()
    splits = {s.strip() for s in split.split(",")}
    if "all" in splits:
        return list(manifest)
    return [o for o in manifest if o.split in splits]


def train_pool(manifest: Optional[List[Omega]] = None) -> List[Omega]:
    """Train omegas, restricted to one flow column if FAIR_TSC_TRAIN_FLOW is high / low."""
    pool = omegas_for("train", manifest)
    if C.TRAIN_FLOW != "all":
        pool = [o for o in pool if o.flow_level == C.TRAIN_FLOW]
    return pool


def by_id(manifest: List[Omega]) -> Dict[int, Omega]:
    return {o.omega_id: o for o in manifest}


class TrainOmegaSampler:
    """Uniform sampling (with replacement) of one train omega per episode.

    The RNG is seeded by the training-run seed, so the five training seeds
    use the same 40 train omegas but in their own order.
    """

    def __init__(self, seed: int, manifest: Optional[List[Omega]] = None):
        self.pool = train_pool(manifest)
        if not self.pool:
            raise ValueError("manifest has no train omegas")
        self.rng = np.random.default_rng(int(seed))

    def sample(self) -> Omega:
        return self.pool[int(self.rng.integers(len(self.pool)))]


def convergence_omegas(k: int, manifest: Optional[List[Omega]] = None) -> List[Omega]:
    """One fixed train omega per train block (change list 1.10)."""
    pool = train_pool(manifest)
    picked = {}
    for o in sorted(pool, key=lambda o: (o.x0, o.y0, o.k)):
        if o.block in picked:
            continue
        if o.k == k:
            picked[o.block] = o
    blocks = sorted({o.block for o in pool})
    missing = [b for b in blocks if b not in picked]
    if missing:
        raise ValueError(f"no train omega with k={k} for blocks {missing}")
    return [picked[b] for b in blocks]
