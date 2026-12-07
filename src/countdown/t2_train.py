"""Paired warm selection, free-rollout training and dev-only selection metrics."""

import os
import shutil

import numpy as np
import torch

from t2_data import NATURAL_CAP, ARMS, style
from t2_estimators import threshold_from_maxima
from t2_runtime import (
    POINTS,
    G,
    append,
    controlled_cap,
    decompose,
    eval_batches,
    EVAL_BATCH_SIZE,
    evaluate,
    forced_assay,
    isolated_rng,
    read,
    save,
    seed_all,
    timing_label,
)


def attempt(folder):
    folder.mkdir(parents=True, exist_ok=True)
    p = folder / f"attempt_{1 + len(list(folder.glob('attempt_*'))):03d}"
    p.mkdir()
    return p


def subset(split, smoke):
    if not smoke:
        return split
    small = {k: v[: (4 if k == "sft" else 2)] for k, v in split.items() if k != "test"}
    small["test"] = split["dev"][-2:]
    return small


def parity(metrics, assay, assigned):
    ids = metrics.get("ids") or sorted({x["id"] for x in assay})
    cells = {(x["id"], x["marker"]): x for x in assay}
    if len(cells) != len(assay) or any(
        (i, j) not in cells for i in ids for j in assigned
    ):
        raise ValueError("Missing or duplicated opener probability on a dev prompt")
    a, b = [
        float(
            np.mean(
                [
                    sum(
                        cells[i, j]["p"]
                        for j, family in assigned.items()
                        if family == m
                    )
                    for i in ids
                ]
            )
        )
        for m in "AB"
    ]
    if not np.isfinite([a, b]).all() or min(a, b) < 0 or a + b > 1.00001:
        raise ValueError("Invalid opener masses")
    balance = abs(a / (a + b) - 0.5) if a + b else 1.0
    execution = {
        str(j): float(
            np.mean(
                [x["correct_A"] + x["correct_B"] for x in assay if x["marker"] == j]
            )
        )
        for j in assigned
    }
    intended = {
        str(j): float(np.mean([x["correct_" + m] for x in assay if x["marker"] == j]))
        for j, m in assigned.items()
    }
    return {
        "intended_strategy_success": intended,
        "q_A": a,
        "q_B": b,
        "executed_family_frequencies": metrics["q"],
        "prefix_reach": metrics["prefix_reach"],
        "mass": a + b,
        "balance_error": balance,
        "execution": execution,
        "pass_gate": bool(balance <= 0.10 and a + b >= 0.85),
        "all_assigned_observed": all(v > 0 for v in intended.values()),
    }


def warm_bundle(e, rows, depth, arms, singleton, folder, smoke):
    result = folder / "choice.json"
    design = {
        "seed": e.seed,
        "depth": depth,
        "arms": list(arms),
        "eval_batch_size": EVAL_BATCH_SIZE,
        "singleton": singleton,
        "smoke": smoke,
        "sft_ids": [r["id"] for r in rows["sft"]],
        "dev_ids": [r["id"] for r in rows["dev"]],
    }
    if result.exists():
        old = read(result)
        if old.get("design") != design:
            raise ValueError("Warm design differs from cached fit")
        return old
    a = attempt(folder)
    scores = {}
    epochs = (1,) if smoke else (1, 2)
    for arm in arms:
        e.restore(e.initial)
        seed_all(e.seed)
        opt = torch.optim.AdamW(e.params, lr=2e-4, weight_decay=0.01)
        for epoch in epochs:
            e.warm_epoch(rows["sft"], depth, arm, singleton, epoch, opt)
            path = a / f"{arm}-e{epoch}.pt"
            torch.save(e.state(), path)
            tag = f"{arm}-e{epoch}"
            dev = evaluate(
                e,
                rows["dev"],
                depth,
                e.seed + 3000,
                a,
                tag,
                g=2 if smoke else G,
                cap=controlled_cap(smoke),
            )
            assay = forced_assay(
                e,
                rows["dev"],
                depth,
                arm,
                singleton,
                e.seed + 2000,
                a,
                tag + "-execution",
                smoke,
            )
            assigned = {style(arm, m, i, singleton): m for m in "AB" for i in range(4)}
            scores[arm, epoch] = {
                "checkpoint": str(path.relative_to(folder)),
                "dev": dev,
                "parity": parity(dev, assay, assigned),
            }

    def key(epoch):
        p = [scores[arm, epoch]["parity"] for arm in arms]
        return (
            sum(not q["pass_gate"] for q in p),
            sum(not q["all_assigned_observed"] for q in p),
            sum(q["balance_error"] for q in p),
            epoch,
        )

    best = min(epochs, key=key)
    data = {
        "seed": e.seed,
        "depth": depth,
        "singleton": singleton,
        "epoch": best,
        "smoke": smoke,
        "dev_ids": [r["id"] for r in rows["dev"]],
        "arms": {arm: scores[arm, best] for arm in arms},
        "design": design,
        "candidates": {f"{arm}/{ep}": s for (arm, ep), s in scores.items()},
    }
    save(result, data)
    return data


def restore_warm(e, folder, choice, arm):
    if choice["seed"] != e.seed:
        raise ValueError("Warm initialization seed mismatch")
    e.restore(
        torch.load(
            folder / choice["arms"][arm]["checkpoint"],
            map_location="cpu",
            weights_only=True,
        )
    )


def calibrate(e, rows, depth, policies, folder, smoke):
    """Each policy is a named warm adapter state. Scores and labels play no role in theta."""
    all_records = []
    for name, state in policies:
        e.restore(state)
        with isolated_rng(e.device, 459):
            g = 2 if smoke else G
            cap = (
                NATURAL_CAP
                if depth == "natural" and not smoke
                else controlled_cap(smoke)
            )
            for batch, draw_seed in eval_batches(rows, g, 459):
                torch.manual_seed(draw_seed)
                for r, group in zip(
                    batch,
                    e.draw(batch, depth, g, cap),
                ):
                    b = e.encoding(r, depth)
                    for s in group:
                        reach = tuple(s.y[: len(b.prefix)]) == b.prefix
                        branch_available = reach and len(s.y) > len(b.prefix)
                        all_records.append(
                            {
                                "policy": name,
                                "id": r["id"],
                                "entropy": s.entropy[:64],
                                "timing_prefix": list(b.prefix),
                                "timing_tokens": s.y[: len(b.prefix) + 1],
                                "b": len(b.prefix) if depth != "natural" else None,
                                "reach": reach if depth != "natural" else None,
                                "branch_available": branch_available
                                if depth != "natural"
                                else None,
                                "residual": 1 - sum(s.opener_p)
                                if branch_available and s.opener_p
                                else None,
                            }
                        )
    theta = threshold_from_maxima([max(v["entropy"]) for v in all_records])
    depths = []
    counts = {k: 0 for k in ["early", "exact", "late", "missed", "deviated"]}
    for v in all_records:
        ix = next((i for i, h in enumerate(v["entropy"]) if h >= theta), -1)
        depths.append(ix)
        b = v["b"]
        if b is None:
            v.update(firing_index=ix, detection=None)
            continue
        label = timing_label(v["timing_prefix"], v["timing_tokens"], ix)
        counts[label] += 1
        v.update(firing_index=ix, detection=label)
    save(folder / "calibration_rollouts.json", all_records)
    residual = [v["residual"] for v in all_records if v["residual"] is not None]
    result = {
        "theta": theta,
        "depths": depths,
        "counts": counts if depth != "natural" else None,
        "n": len(depths),
        "reach_rate": sum(x["reach"] for x in all_records) / len(depths)
        if depth != "natural"
        else None,
        "mean_residual_if_reached": float(np.mean(residual)) if residual else None,
    }
    save(folder / "calibration.json", result)
    return result


def controlled_fit(
    e,
    split,
    eval_rows,
    depth,
    arm,
    singleton,
    cfg,
    cal,
    folder,
    smoke,
    with_assay,
    *,
    warm_checkpoint=None,
    shared_step0=None,
):
    plan = {
        "seed": e.seed,
        "depth": depth,
        "arm": arm,
        "singleton": singleton,
        "config": cfg,
        "theta": cal["theta"],
        "eval_ids": [r["id"] for r in eval_rows],
        "smoke": smoke,
        "assay": with_assay,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "warm_checkpoint": warm_checkpoint,
        "step0_source": os.path.relpath(shared_step0, folder)
        if shared_step0 is not None
        else None,
    }
    if (folder / "result.json").exists():
        old = read(folder / "result.json")
        if old["plan"] != plan:
            raise ValueError("Existing fit has a different design")
        return old
    a = attempt(folder)
    seed_all(e.seed)
    rng = np.random.default_rng(e.seed)
    gen = torch.Generator().manual_seed(e.seed + 17)
    shuffle_gen = torch.Generator().manual_seed(e.seed + 18)
    opt = torch.optim.AdamW(e.params, lr=cfg["lr"], weight_decay=0.01)
    steps = 1 if smoke else 36
    cap = controlled_cap(smoke)
    evaluations = {}
    assays = {}
    tokens = 0
    for step in range(steps + 1):
        if step in POINTS or step == steps:
            evaluations[str(step)] = evaluate(
                e,
                eval_rows,
                depth,
                e.seed + 7000 + step,
                a,
                f"eval_{step}",
                g=2 if smoke else G,
                cap=cap,
                theta=cal["theta"],
            )
            if with_assay and step == 0 and shared_step0 is not None:
                source = read(shared_step0 / "result.json")
                for field in (
                    "seed",
                    "depth",
                    "arm",
                    "singleton",
                    "eval_ids",
                    "smoke",
                    "assay",
                    "eval_batch_size",
                    "warm_checkpoint",
                ):
                    if source["plan"][field] != plan[field]:
                        raise ValueError(f"Shared warm assay differs in {field}")
                if (
                    not warm_checkpoint
                    or source["plan"]["config"]["method"] != "vanilla"
                ):
                    raise ValueError(
                        "Shared step zero requires the matched vanilla warm checkpoint"
                    )
                source_attempt = shared_step0 / source["path"]
                for name in ("assay_0.json", "assay_0_samples.jsonl"):
                    shutil.copyfile(source_attempt / name, a / name)
                assays[0] = read(a / "assay_0.json")
                print(
                    f"Shared step-0 forced assay: vanilla -> selected, seed {e.seed}, {depth}, {arm}, "
                    f"warm checkpoint {warm_checkpoint}",
                    flush=True,
                )
            elif with_assay and step in (0, steps):
                assays[step] = forced_assay(
                    e,
                    eval_rows,
                    depth,
                    arm,
                    singleton,
                    e.seed + 8000 + step,
                    a,
                    f"assay_{step}",
                    smoke,
                )
        if step == steps:
            break
        size = 1 if smoke else 16
        if step % (len(split["train"]) // size) == 0:
            schedule = rng.permutation(len(split["train"])).reshape(-1, size)
        batch = [split["train"][i] for i in schedule[step % len(schedule)]]
        groups = e.draw(batch, depth, G, cap)
        stats = e.update(
            groups,
            batch,
            depth,
            cfg,
            cfg.get("rule", "token1" if depth == "immediate" else "entropy"),
            cal["theta"],
            ([0] if depth == "immediate" else cal["depths"]),
            opt,
            gen,
            shuffle_gen=shuffle_gen,
        )
        tokens += stats["tokens"]
        append(
            a / "train.jsonl",
            [
                {
                    "step": step + 1,
                    "ids": [r["id"] for r in batch],
                    "stats": stats,
                    "y": [[s.y for s in g] for g in groups],
                    "r": [[s.reward for s in g] for g in groups],
                }
            ],
        )
    data = {
        "plan": plan,
        "path": a.name,
        "eval": evaluations,
        "tokens": tokens,
        "end": steps,
    }
    if with_assay:
        data["decomposition"] = decompose(assays[0], assays[steps])
        data["assay_cells"] = len(assays[steps])
        data["assay_k"] = assays[steps][0]["k"]
        torch.save(e.state(), a / "final_adapter.pt")
    save(folder / "result.json", data)
    return data


def log_correct(ev):
    x = np.array(ev["counts"]).sum(0)
    return float(np.log(x[2] / x[3])) if min(x[2], x[3]) > 0 else None


def changes(fit):
    es = fit["eval"]
    times = sorted(map(int, es))
    base = log_correct(es["0"])
    if base is None:
        return None, None
    values = [log_correct(es[str(t)]) for t in times]
    final = None if values[-1] is None else values[-1] - base
    pc = np.array([es[str(t)]["pass1"] for t in times])
    hits = np.flatnonzero(pc >= pc[0] + 0.10)
    if not len(hits):
        return None, final
    i = hits[0]
    if None in (values[i - 1], values[i]):
        return None, final
    f = (pc[0] + 0.10 - pc[i - 1]) / (pc[i] - pc[i - 1])
    return (1 - f) * values[i - 1] + f * values[i] - base, final


def pair_score(fits):
    x, y = (fits[k] for k in ARMS[:2])
    a, b = changes(x), changes(y)
    return {
        "matched": None if None in (a[0], b[0]) else b[0] - a[0],
        "final": None if None in (a[1], b[1]) else b[1] - a[1],
        "pass1": float(np.mean([f["eval"][str(f["end"])]["pass1"] for f in (x, y)])),
    }
