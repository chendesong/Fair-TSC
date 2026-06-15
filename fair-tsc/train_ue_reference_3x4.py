"""Train the shared UE/IPPO reference checkpoint for the 3x4 benchmark."""

from grid_benchmark_common_3x4_5x5 import run_ue_reference


if __name__ == "__main__":
    run_ue_reference("3x4", description=__doc__ or "")
