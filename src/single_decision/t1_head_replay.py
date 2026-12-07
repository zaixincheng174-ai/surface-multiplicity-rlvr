"""3 × 2 × 2 frozen-output-row factorial on both development partitions."""

import itertools
from functools import partial

import torch

from t1_data import DEV, MIRRORS, check_data
from t1_geometry import MAIN_SEED, actual_draw, contrast
from t1_policy import (
    Run,
    apply_step,
    benchmark,
    cli,
    deadline,
    load_policy,
    objective,
    odds_from_probs,
    probabilities,
    samples,
    save,
)

LR = 5e-4
EPS = 1e-8
RULES = ("adam", "zero_moment", "sign")


def update_rows(w, grad, rule, optimizer, wd):
    if rule == "adam":
        apply_step(optimizer, [w], [grad])
    else:
        with torch.no_grad():
            if rule == "zero_moment":
                direction = grad / (grad.abs() + EPS)
            elif rule == "sign":
                direction = grad.sign()
            else:
                raise ValueError(rule)
            w.mul_(1 - LR * wd).add_(direction, alpha=-LR)


def replay(b, exact, rule, wd, steps, record):
    w = torch.nn.Parameter(b.weight.clone())
    optimizer = (
        torch.optim.AdamW(
            [w], lr=LR, betas=(0.9, 0.999), weight_decay=wd, eps=EPS, foreach=False
        )
        if rule == "adam"
        else None
    )

    def read(ix):
        return b.head_logits(ix, w) + b.bias[ix]

    drift = []
    for step in range(steps + 1):
        stats = probabilities(b, read)
        value = odds_from_probs(stats)
        if step == 0:
            start = value
        drift.append(value - start)
        record(step=step, dL=drift[-1], **stats)
        if step == steps:
            break
        ix, u = actual_draw(b.data, MAIN_SEED, step)
        z = read(ix)
        if step == 0:
            b.certify(z, ix)
        acts = None if exact else samples(z, u)
        (grad,) = torch.autograd.grad(-objective(z, b.groups[ix], acts), w)
        update_rows(w, grad, rule, optimizer, wd)
    return drift


def run_head(run, smoke, factory=load_policy):
    policy = factory(torch.bfloat16)
    for p in policy.params:
        p.requires_grad_(False)
    summary = {}
    effects = {}
    for part in ["p1"] if smoke else DEV:
        forks = {}
        for mirror in MIRRORS:
            b = benchmark(policy, part, mirror, smoke)
            for exact, rule, wd in itertools.product((False, True), RULES, (0.0, 0.01)):
                key = "/".join(
                    [
                        "exact" if exact else "sampled",
                        rule,
                        str(wd),
                    ]
                )

                record = partial(
                    run.record,
                    "head",
                    partition=part,
                    mirror=mirror,
                    cell=key,
                    probe_ids=[b.data.ids[i] for i in b.probes],
                )

                curve = replay(b, exact, rule, wd, 2 if smoke else 48, record)
                forks.setdefault(key, []).append(curve)
            run.record(
                "head_calibration", partition=part, mirror=mirror, max_error=b.max_error
            )
        summary[part] = {
            key: [contrast(pair) for pair in zip(*curves)]
            for key, curves in forks.items()
        }
        effects[part] = {}
        for estimator, wd in itertools.product(("exact", "sampled"), (0.0, 0.01)):
            cells = {rule: summary[part][f"{estimator}/{rule}/{wd}"] for rule in RULES}
            effects[part][f"{estimator}/{wd}"] = {
                f"{left}_minus_{right}": [
                    {k: a[k] - b[k] for k in a}
                    for a, b in zip(cells[left], cells[right], strict=True)
                ]
                for left, right in (("adam", "zero_moment"), ("zero_moment", "sign"))
            }
    save(
        run.path / "results.json",
        {
            "smoke": smoke,
            "lr": LR,
            "eps": EPS,
            "factorial": summary,
            "matched_rule_differences": effects,
        },
    )


if __name__ == "__main__":
    args = cli(__doc__)
    if args.check_data:
        print(check_data())
    else:
        with deadline(args.sanity):
            run_head(Run(args.output, "head", args.sanity), args.sanity)
