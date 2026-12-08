"""Record the frozen pi_NC on every omega (change list 1.19 step 3).

    python record_nc_reference.py --ckpt <ippo ckpt> --nc-dir <dir>

Runs the IPPO policy once (no training) on all 82 omegas and stores
R_i^NC(t; omega) per step in <nc-dir>/omega_XXX.npz.  The same run is the
IPPO baseline evaluation (change list 1.18): its episode_rows.csv /
intersection_rows.csv are written to <nc-dir>/eval.
Training/evaluation of the other methods then use FAIR_TSC_NC_DIR=<nc-dir>.
"""

import argparse
import os

import config as C
from evaluate_split import evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--nc-dir", required=True)
    p.add_argument("--split", default="all")
    p.add_argument("--omega-ids", type=int, nargs="*", default=None)
    g = p.add_mutually_exclusive_group()
    g.add_argument("--deterministic", dest="deterministic", action="store_true", default=C.EVAL_DETERMINISTIC)
    g.add_argument("--stochastic", dest="deterministic", action="store_false")
    a = p.parse_args()
    evaluate(
        a.ckpt, a.split, os.path.join(a.nc_dir, "eval"),
        method="ippo", nc_dir=None, save_nc_dir=a.nc_dir,
        deterministic=a.deterministic, omega_ids=a.omega_ids,
    )


if __name__ == "__main__":
    main()
