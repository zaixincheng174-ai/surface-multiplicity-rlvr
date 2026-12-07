"""T3a natural entropy calibration and token-matched GSM8K baseline selection."""

from t3_data import load
from t3_runtime import (
    calibrate,
    collect,
    evaluate,
    first_hit,
    save,
    train_budget,
    write_lines,
)
from t3_config import CAP, G, MODELS, SCREEN_BUDGET, configs, select


def run(folder, factory, *, budget=SCREEN_BUDGET, cap=CAP, g=G, split=None):
    split = (
        split
        if split is not None
        else {k: load(k) for k in ("rubric_dev", "dev_select", "rl_train")}
    )
    # Both warm calibration samples precede RL. Keep just one model resident at a time.
    llama = factory("t4", 201)
    llama_rows, _ = collect(
        llama, split["rubric_dev"], 6040, "base", g, cap, keep_entropy=True
    )
    del llama
    e = factory("t3", 42)
    theta = calibrate(e, split, folder, g, cap)["theta"]
    evaluate(
        e,
        split["rubric_dev"],
        6040,
        "base",
        folder / "rubric_dev_qwen_base.jsonl",
        theta,
        g,
        cap,
    )
    for row in llama_rows:
        row["entropy_hit_index"] = first_hit(row.pop("pre_token_entropy"), theta)
    write_lines(folder / "rubric_dev_llama_base.jsonl", llama_rows)
    out = []
    for i, cfg in enumerate(configs()):
        path = folder / "configs" / f"{i:02d}"
        e.reset()
        fit = train_budget(
            e, split["rl_train"], cfg, theta, budget, path, group=g, maxlen=cap
        )
        fit["dev"] = evaluate(
            e,
            split["dev_select"],
            6001,
            "config_" + str(i),
            path / "dev_select_eval.jsonl",
            theta,
            g,
            cap,
            True,
        )
        save(path / "result.json", fit)
        out.append(fit)
        save(folder / "screen.json", out)
    best = select(out) | dict(
        source="dev_select",
        dev_ids=[r["id"] for r in split["dev_select"]],
        model=list(MODELS["t3"]),
    )
    save(folder / "BEST_BASELINE.json", best)
    return best


if __name__ == "__main__":
    from t3_smoke import entry

    entry("t3a")
