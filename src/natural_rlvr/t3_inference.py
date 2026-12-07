"""Seed-level inference and optional aggregation of externally adjudicated GSM8K families."""

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev
from t3_config import SEEDS


TASKS = {"gsm8k_150": "test_150", "svamp_150": "svamp_150"}
ARMS = ("vanilla", "our_method", "best_baseline")
T95_DF2 = math.sqrt(2 * 0.9**2 / (1 - 0.9**2))


def lower95(diffs):
    if len(diffs) != 3 or not all(math.isfinite(v) for v in diffs):
        raise ValueError("Three finite paired differences required")
    return dict(
        differences=list(diffs),
        mean=mean(diffs),
        lower95=mean(diffs) - T95_DF2 * stdev(diffs) / math.sqrt(3),
        df=2,
    )


def paired(fits, tasks=TASKS, metrics=("pass1", "pass8")):
    rows = {(r["seed"], r["arm"]): r for r in fits}
    if len(rows) != len(fits) or set(rows) != {(s, a) for s in SEEDS for a in ARMS}:
        raise ValueError("Incomplete paired matrix")
    out = {}
    for task in tasks:
        out[task] = {}
        for treatment, reference in (
            ("our_method", "vanilla"),
            ("our_method", "best_baseline"),
            ("best_baseline", "vanilla"),
        ):
            out[task][treatment + "-minus-" + reference] = {
                metric: lower95(
                    [
                        rows[s, treatment]["eval"][task][metric]
                        - rows[s, reference]["eval"][task][metric]
                        for s in SEEDS
                    ]
                )
                for metric in metrics
            }
    return out


def coverage(rows, labels):
    """Rows from one final 150x8 file; labels map (problem_id, rollout_index) to final rubric class."""
    supported = {f"F{i}" for i in range(1, 7)}
    classes = supported | {"UNS", "AMB", "UNC"}
    positives = {
        (r["problem_id"], r["rollout_index"]) for r in rows if r["verified_reward"]
    }
    if positives != set(labels) or not set(labels.values()) <= classes:
        raise ValueError("Adjudicated labels must cover exactly the verified successes")
    groups = {}
    for row in rows:
        problem = row["problem_id"]
        ix = row["rollout_index"]
        draws = groups.setdefault(problem, {})
        if ix in draws:
            raise ValueError("Duplicate solution")
        draws[ix] = labels.get((problem, ix))
    if not groups or any(set(v) != set(range(8)) for v in groups.values()):
        raise ValueError("Expected eight traces per problem")
    return mean(len(set(v.values()) & supported) >= 2 for v in groups.values())


def annotated(main, labels_path):
    summary = json.loads((main / "results.json").read_text())
    by_fit = {(seed, arm): {} for seed in SEEDS for arm in ARMS}
    with labels_path.open() as stream:
        for line in stream:
            r = json.loads(line)
            if r["model"] != summary["model"][0]:
                raise ValueError("Mismatched annotation model")
            fit = by_fit[r["seed"], r["arm"]]
            key = (r["problem_id"], r["rollout_index"])
            if key in fit:
                raise ValueError("Duplicate annotation")
            fit[key] = r["family"]
    fits = []
    for (seed, arm), labels in by_fit.items():
        with (main / str(seed) / arm / "gsm8k_150_eval.jsonl").open() as f:
            rows = [json.loads(line) for line in f]
        fits.append(
            dict(
                seed=seed,
                arm=arm,
                eval={"gsm8k_150": {"coverage8": coverage(rows, labels)}},
            )
        )
    return dict(
        model=summary["model"],
        fits=fits,
        paired=paired(fits, tasks=["gsm8k_150"], metrics=["coverage8"]),
        units="probability difference",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--main", type=Path, required=True)
    parser.add_argument("--adjudicated-labels", type=Path, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            annotated(args.main, args.adjudicated_labels), indent=2, allow_nan=False
        )
    )
