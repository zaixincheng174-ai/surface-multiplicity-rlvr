"""Balanced nine-tag permuted binding, with equally many tags on one valid and one invalid option."""

import torch

from t1_data import MIRRORS, check_data
from t1_geometry import contrast, trajectory
from t1_policy import OPTIMIZERS, Run, cli, deadline, load_policy, save


def run_nine(run, smoke, factory=load_policy):
    policy = factory(torch.bfloat16)
    result = {}
    for name in OPTIMIZERS:
        arms = [
            trajectory(policy, "permuted9", m, name, run, smoke, 2 if smoke else 48)
            for m in MIRRORS
        ]
        result[name] = {
            "arms": dict(zip(MIRRORS, arms)),
            "paired": [
                {"step": x["step"], **contrast([x["dL"], y["dL"]])}
                for x, y in zip(*arms)
            ],
        }
    save(
        run.path / "results.json",
        {
            "smoke": smoke,
            "ntrain": 36 if smoke else 126,
            "block_size": 9,
            "groups": [4, 1, 4],
            "optimizers": result,
        },
    )


if __name__ == "__main__":
    args = cli(__doc__)
    if args.check_data:
        print(check_data())
    else:
        with deadline(args.sanity):
            run_nine(Run(args.output, "permuted9", args.sanity), args.sanity)
