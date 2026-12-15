"""Per-omega records of the frozen non-cooperative reference pi_NC.

For every omega (82 = train + val + test) the frozen IPPO policy is run once
(record_nc_reference.py) and its per-step raw rewards R_i^NC(t; omega)
are stored, [N_step, N] in env.agent_ids order (change list 1.12, 1.14,
1.19 step 3).  G_i^NC(omega) is their column sum.
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import numpy as np


def record_path(nc_dir: str, omega_id: int) -> str:
    return os.path.join(nc_dir, f"omega_{int(omega_id):03d}.npz")


def save_record(nc_dir: str, omega, agent_ids: List[str], raw_rewards: np.ndarray, meta: Dict) -> str:
    os.makedirs(nc_dir, exist_ok=True)
    path = record_path(nc_dir, omega.omega_id)
    np.savez_compressed(
        path,
        raw_rewards=np.asarray(raw_rewards, dtype=np.float64),
        agent_ids=np.asarray(agent_ids),
        omega_id=int(omega.omega_id),
        sumo_seed=int(omega.sumo_seed),
        route_file=os.path.basename(omega.route_file),
        meta=json.dumps(meta, sort_keys=True, default=str),
    )
    return path


class NCReference:
    """Loads and caches NC records; checks agent order and episode length."""

    def __init__(self, nc_dir: str, agent_ids: List[str], n_steps: int):
        if not nc_dir:
            raise ValueError("FAIR_TSC_NC_DIR is not set (run record_nc_reference.py first)")
        self.nc_dir = nc_dir
        self.agent_ids = list(agent_ids)
        self.n_steps = int(n_steps)
        self._cache: Dict[int, np.ndarray] = {}

    def has(self, omega_id: int) -> bool:
        return os.path.exists(record_path(self.nc_dir, omega_id))

    def require(self, omegas) -> None:
        missing = [o.omega_id for o in omegas if not self.has(o.omega_id)]
        if missing:
            raise FileNotFoundError(f"NC records missing in {self.nc_dir} for omega_id {missing}")

    def rewards(self, omega_id: int) -> np.ndarray:
        omega_id = int(omega_id)
        if omega_id not in self._cache:
            with np.load(record_path(self.nc_dir, omega_id), allow_pickle=False) as z:
                ids = [str(a) for a in z["agent_ids"]]
                if ids != self.agent_ids:
                    raise ValueError(f"NC record {omega_id}: agent order {ids} != {self.agent_ids}")
                arr = np.asarray(z["raw_rewards"], dtype=np.float64)
            if arr.shape != (self.n_steps, len(self.agent_ids)):
                raise ValueError(f"NC record {omega_id}: shape {arr.shape} != {(self.n_steps, len(self.agent_ids))}")
            self._cache[omega_id] = arr
        return self._cache[omega_id]

    def measure(self, omega_id: int, key: str) -> np.ndarray:
        """Per-step measure of the pi_NC episode ([T, N]) from <nc_dir>/eval/steps (written by record_nc_reference.py)."""
        path = os.path.join(self.nc_dir, "eval", "steps", f"omega_{int(omega_id):03d}.npz")
        with np.load(path, allow_pickle=False) as z:
            ids = [str(a) for a in z["agent_ids"]]
            if ids != self.agent_ids:
                raise ValueError(f"NC steps {omega_id}: agent order {ids} != {self.agent_ids}")
            arr = np.asarray(z[key], dtype=np.float64)
        if arr.shape != (self.n_steps, len(self.agent_ids)):
            raise ValueError(f"NC steps {omega_id}: shape {arr.shape} != {(self.n_steps, len(self.agent_ids))}")
        return arr

    def meta(self, omega_id: int) -> Optional[Dict]:
        with np.load(record_path(self.nc_dir, omega_id), allow_pickle=False) as z:
            return json.loads(str(z["meta"]))
