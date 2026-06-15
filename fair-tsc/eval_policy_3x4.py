"""Evaluate a Fair-TSC/MAPPO checkpoint on the 3x4 benchmark."""

from grid_benchmark_common_3x4_5x5 import run_policy_eval


if __name__ == "__main__":
    run_policy_eval("3x4")
