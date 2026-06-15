"""Train the shared UE/IPPO reference checkpoint for the 5x5 benchmark."""

from grid_benchmark_common_3x4_5x5 import run_ue_reference


if __name__ == "__main__":
    run_ue_reference("5x5", description=__doc__ or "")
