"""Train the non-cooperative IPPO reference pi_NC (change list 1.10, 1.19 step 2).

Each intersection maximises only its own reward with a LOCAL critic
V(o_i, i) (paper: "without shared rewards, critics, or communication");
the actor is parameter-shared with an agent identifier, as for MAPPO.
One train omega is drawn per episode.  Every FAIR_TSC_CONV_EVAL_EVERY_N
episodes the frozen current policy is evaluated on one fixed train omega
per train block (k = FAIR_TSC_CONV_EVAL_K) -> convergence_eval.csv, one
return curve per block, and a conv_ep_XXXX.pt checkpoint is saved.

After convergence: record_nc_reference.py --ckpt <chosen ckpt>.
"""

from train_fair_tsc_cox_merged import train


def main():
    train("ippo")


if __name__ == "__main__":
    main()
