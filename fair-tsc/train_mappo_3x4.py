"""Train vanilla MAPPO on the 3x4 benchmark without touching 4x4 code."""

from grid_benchmark_common_3x4_5x5 import run_training


if __name__ == "__main__":
    run_training("3x4", fairness_enabled=False, description=__doc__ or "")
