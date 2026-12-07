"""Paired GSM8K training, shared base evaluation and fixed OOD transfer."""

from t3_rubric import inspect_freeze
from t3_data import load
from t3_config import (
    load_freezes,
    CAP,
    FIT_BUDGET,
    G,
    MODELS,
    SCREEN_BUDGET,
    SEEDS,
    VANILLA,
    our_config,
)
from t3_runtime import evaluate, save, train_budget

from t3_inference import TASKS, paired


def assess(e, split, seed, arm, path, theta, g, cap, rubric_freeze, expected=None):
    current = inspect_freeze(rubric_freeze)
    if expected is not None and current != expected:
        raise ValueError("Rubric freeze changed within the paired matrix")
    return {
        name: evaluate(
            e,
            split[key],
            seed * 100 + task_i,
            arm,
            path / (name + "_eval.jsonl"),
            theta,
            g,
            cap,
        )
        for task_i, (name, key) in enumerate(TASKS.items())
    }


def run(
    stage,
    folder,
    freezes,
    factory,
    *,
    budget=FIT_BUDGET,
    screen_budget=SCREEN_BUDGET,
    cap=CAP,
    g=G,
    split=None,
    rubric_freeze=None,
):
    committed = inspect_freeze(rubric_freeze)
    if split is None:
        needed = ["rl_train", *TASKS.values()]
        split = {name: load(name) for name in needed}
    ids = [r["id"] for r in split["dev_select"]] if "dev_select" in split else None
    frozen, baseline = load_freezes(
        freezes, budget=screen_budget, dev_ids=ids, cap=cap, group=g
    )
    theta = frozen["theta"]
    configs = dict(
        vanilla=VANILLA, our_method=our_config(), best_baseline=baseline["selected"]
    )
    fits = []
    bases = {}
    for seed in SEEDS:
        e = factory(stage, seed)
        section = folder / str(seed)
        bases[str(seed)] = assess(
            e,
            split,
            seed,
            "shared_base",
            section / "shared_base",
            theta,
            g,
            cap,
            rubric_freeze,
            committed,
        )
        save(section / "shared_base" / "metrics.json", bases[str(seed)])
        for arm, cfg in configs.items():
            path = section / arm
            e.reset()
            fit = train_budget(
                e, split["rl_train"], cfg, theta, budget, path, group=g, maxlen=cap
            )
            fit.update(
                arm=arm,
                shared_step0=f"{seed}/shared_base",
                eval=assess(
                    e, split, seed, arm, path, theta, g, cap, rubric_freeze, committed
                ),
            )
            save(path / "result.json", fit)
            fits.append(fit)
        del e
    result = dict(
        model=list(MODELS[stage]),
        seeds=list(SEEDS),
        arms=configs,
        theta_nat=theta,
        rubric_freeze=committed,
        tokens_per_fit=budget,
        base=bases,
        fits=fits,
        paired=paired(fits),
        units="probability difference",
        semantic_coverage="pending blinded rubric annotations",
    )
    save(folder / "results.json", result)
    return result


if __name__ == "__main__":
    from t3_smoke import entry

    entry("t3b")
