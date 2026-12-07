"""Controlled development screen, same-history branch test and saved-batch diagnostics."""

import itertools
import math
from dataclasses import asdict
from functools import partial

import numpy as np
import torch

from t2_data import ARMS, controlled
from t2_estimators import METHODS
from t2_runtime import (
    G,
    append,
    continuation_cap,
    controlled_cap,
    entry,
    evaluate,
    isolated_rng,
    save,
)
from t2_train import (
    attempt,
    calibrate,
    controlled_fit,
    pair_score,
    restore_warm,
    subset,
    warm_bundle,
)

LRS = (1e-5, 2e-5)
FLOORS = (0.03, 0.05)


def group_projection(actions, rewards, prob, v, center, tau):
    """Projected gradient in tabular logit coordinates. Last axis indexes rollouts."""
    a = np.asarray(actions)
    r = np.asarray(rewards)
    p = np.asarray(prob)
    score = v[a] - center
    w = 1 / np.maximum(p, tau)
    advantage = r - r.mean(-1, keepdims=True)
    snis = ((w * r).sum(-1, keepdims=True) - w * r) / (w.sum(-1, keepdims=True) - w)
    return {
        "vanilla": (advantage * score).mean(-1),
        "invpi_mean": (advantage * w / w.mean(-1, keepdims=True) * score).mean(-1),
        "invpi_snis": ((r - snis) * w * score).mean(-1),
        "raw_branch_loo": (advantage * w * v[a]).mean(-1),
    }


def semantic_direction(p, assignment):
    q = np.asarray(p)
    m = np.asarray(assignment)
    return np.where(
        m == 0, q / q[m == 0].sum(), np.where(m == 1, -q / q[m == 1].sum(), 0.0)
    )


def exact_e9(p, assignment, rho, tau=0.03):
    """Integrate multinomial action counts and independent Bernoulli rewards exactly at G=8."""
    p = np.asarray(p, dtype=float)
    rho = np.asarray(rho)
    m = np.asarray(assignment)
    assert np.isclose(p.sum(), 1) and np.all(p >= 0)
    v = semantic_direction(p, m)
    center = p @ v
    bars = np.array(list(itertools.combinations_with_replacement(range(len(p)), G)))
    freq = np.stack([(bars == i).sum(1) for i in range(len(p))], 1)
    fac = np.array([math.factorial(i) for i in range(G + 1)])
    mass = math.factorial(G) / np.prod(fac[freq], 1) * np.prod(p**freq, 1)
    assert abs(mass.sum() - 1) < 1e-10
    coef = {k: [] for k in METHODS}
    for j in range(G):
        unit = np.zeros_like(bars, dtype=float)
        unit[:, j] = 1.0
        for k, grad in group_projection(bars, unit, p[bars], v, center, tau).items():
            coef[k].append(grad)
    out = {}
    for k, terms in coef.items():
        c = np.stack(terms, 1)
        mu = (c * rho[bars]).sum(1)
        var = (c * c * rho[bars] * (1 - rho[bars])).sum(1)
        avg = mass @ mu
        out[k] = {
            "mean": float(avg),
            "variance": max(0.0, float(mass @ (var + mu * mu) - avg * avg)),
        }
    rhs = (G - 1) / G * (v * (p / np.maximum(p, tau)) * (rho - p @ rho)).sum()
    assert abs(rhs - out["raw_branch_loo"]["mean"]) < 1e-10
    return {
        "estimators": out,
        "analytic_raw": float(rhs),
        "all_protected_above_floor": bool(np.all(p[m != 2] >= tau)),
    }


def paired_synthetic_moments(p, assignment, rho, seed, replicates=8192, tau=0.03):
    p = np.asarray(p, dtype=float)
    rho = np.asarray(rho, dtype=float)
    exact = exact_e9(p, assignment, rho, tau)
    rng = np.random.default_rng(seed)
    actions = rng.choice(len(p), size=(replicates, G), p=p)
    rewards = (rng.random(actions.shape) < rho[actions]).astype(float)
    v = semantic_direction(p, assignment)
    projected = group_projection(actions, rewards, p[actions], v, p @ v, tau)
    comparison = {}
    for method, draws in projected.items():
        mean = float(draws.mean())
        var = float(draws.var(ddof=1))
        reference = exact["estimators"][method]
        comparison[method] = {
            "exact": reference,
            "empirical": {"mean": mean, "variance": var},
            "mean_error": mean - reference["mean"],
            "variance_error": var - reference["variance"],
            "mean_mc_se": math.sqrt(var / replicates),
        }
    return {
        "p": p.tolist(),
        "rho": rho.tolist(),
        "assignment": list(assignment),
        "tau": tau,
        "group_size": G,
        "replicates": replicates,
        "seed": seed,
        "analytic_raw": exact["analytic_raw"],
        "all_protected_above_floor": exact["all_protected_above_floor"],
        "comparison": comparison,
    }


def same_history(e, dev, depth, arm, singleton, folder, smoke):
    anchor = paired_synthetic_moments(
        [0.0875] * 4 + [0.35, 0.30], [0] * 4 + [1, 2], [0.6] * 5 + [0.2], 591
    )
    assert abs(anchor["analytic_raw"]) < 1e-12
    save(folder / "e9_above_floor_reference.json", anchor)
    data = []
    synthetic = []
    with isolated_rng(e.device, 591):
        for row in dev[: 1 if smoke else 64]:
            b = e.encoding(row, depth)
            reps = 2 if smoke else 8
            groups = e.draw(
                [row] * reps,
                depth,
                G,
                continuation_cap(controlled_cap(smoke), b.prefix),
                forced=[list(b.prefix)] * reps,
            )
            known = np.array(groups[0][0].opener_p, dtype=float)
            p = np.append(known, max(0.0, 1 - sum(known)))
            p /= p.sum()
            m = [
                int(j == singleton) if arm == "4A-1B" else int(j != singleton)
                for j in range(5)
            ] + [2]
            v = semantic_direction(p, m)
            center = p @ v
            vals = {k: [] for k in METHODS}
            for group in groups:
                assert all(s.ctx == list(b.chat + b.prefix) for s in group)
                ids = [
                    b.openings.index(s.y[0]) if s.y[0] in b.openings else 5
                    for s in group
                ]
                for key, value in group_projection(
                    ids,
                    [s.reward for s in group],
                    np.exp([s.lp[0] for s in group]),
                    v,
                    center,
                    0.03,
                ).items():
                    vals[key].append(float(value))
            exact = paired_synthetic_moments(p, m, [0.6] * 5 + [0.2], 91591 + row["id"])
            synthetic.append({"id": row["id"], **exact})
            data.append(
                {
                    "id": row["id"],
                    "history": list(b.chat + b.prefix),
                    "p": p.tolist(),
                    "groups": reps,
                    "real_execution": {
                        k: {
                            "mean": float(np.mean(vv)),
                            "variance": float(np.var(vv, ddof=1)),
                            "draws": vv,
                        }
                        for k, vv in vals.items()
                    },
                    "synthetic_comparison_file": "same_history_synthetic.json",
                }
            )
            append(
                folder / "same_history_samples.jsonl",
                [
                    {
                        "id": row["id"],
                        "group": i,
                        "y": s.y,
                        "lp1": s.lp[0],
                        "reward": s.reward,
                    }
                    for i, gp in enumerate(groups)
                    for s in gp
                ],
            )
    save(folder / "same_history.json", data)
    save(folder / "same_history_synthetic.json", synthetic)


def saved_batch(e, dev, depth, arm, cal, folder, smoke):
    batch = dev[: 2 if smoke else 16]
    state = e.state()
    with isolated_rng(e.device, 557):
        groups = e.draw(batch, depth, G, controlled_cap(smoke))
    save(
        folder / "saved_batch.json",
        {
            "ids": [r["id"] for r in batch],
            "rollouts": [[asdict(s) for s in gp] for gp in groups],
        },
    )
    output = {}
    rules = ("token1", "entropy", "random", "oracle")
    for kind in METHODS:
        for rule in rules if not smoke else ("entropy",):
            for mode in ("full", "branch_weight", "branch_score", "shuffle"):
                if smoke and mode != "full":
                    continue
                if kind == "vanilla" and mode in ("shuffle", "branch_weight"):
                    continue
                e.restore(state)
                opt = torch.optim.AdamW(e.params, lr=2e-5, weight_decay=0.01)
                cfg = {
                    "method": kind,
                    "tau": 0.03,
                    "branch_only": mode == "branch_weight",
                    "score_only": mode == "branch_score",
                    "shuffle": mode == "shuffle",
                }
                output[f"{kind}/{rule}/{mode}"] = e.update(
                    groups,
                    batch,
                    depth,
                    cfg,
                    rule,
                    cal["theta"],
                    [0] if depth == "immediate" else cal["depths"],
                    opt,
                    torch.Generator().manual_seed(777),
                    audit=True,
                )
    if depth == "delayed":
        e.restore(state)
        with isolated_rng(e.device, 557):
            fixed = e.draw(
                batch,
                depth,
                G,
                continuation_cap(
                    controlled_cap(smoke), e.encoding(batch[0], depth).prefix
                ),
                forced=[list(e.encoding(r, depth).prefix) for r in batch],
            )
        save(
            folder / "compulsory_prefix_batch.json",
            {
                "ids": [r["id"] for r in batch],
                "rollouts": [[asdict(s) for s in gp] for gp in fixed],
            },
        )
        for method, rule in [
            ("vanilla", "token1"),
            ("invpi_mean", "token1"),
            ("invpi_mean", "oracle"),
        ]:
            e.restore(state)
            output[f"compulsory/{method}/{rule}"] = e.update(
                fixed,
                batch,
                depth,
                {"method": method, "tau": 0.03},
                rule,
                cal["theta"],
                [0] if depth == "immediate" else cal["depths"],
                torch.optim.AdamW(e.params, lr=2e-5, weight_decay=0.01),
                torch.Generator().manual_seed(777),
                audit=True,
            )
    e.restore(state)
    save(folder / "batch_diagnostics.json", output)


def candidates():
    return [
        {"method": m, "tau": t, "lr": lr}
        for m in METHODS
        for t in (FLOORS if m != "vanilla" else (0.03,))
        for lr in LRS
    ]


def select_method(rows):
    van = [r for r in rows if r["cfg"]["method"] == "vanilla"]
    ref = max(
        van,
        key=lambda r: (
            np.mean([v["pass1"] for v in r["depths"].values()]),
            -r["cfg"]["lr"],
        ),
    )
    allowed = [
        r
        for r in rows
        if r["cfg"]["method"] != "vanilla"
        and all(
            v["pass1"] >= ref["depths"][d]["pass1"] - 0.02 - 1e-12
            for d, v in r["depths"].items()
        )
    ]
    if not allowed:
        return {"status": "no_accuracy_eligible_intervention", "reference": ref["cfg"]}
    metric = (
        "matched"
        if all(v["matched"] is not None for r in allowed for v in r["depths"].values())
        else "final"
    )
    allowed = [
        r for r in allowed if all(v[metric] is not None for v in r["depths"].values())
    ]
    if not allowed:
        return {"status": "undefined_correct_odds", "reference": ref["cfg"]}
    chosen = min(
        allowed, key=lambda r: sum(abs(v[metric]) for v in r["depths"].values())
    )
    return {
        "status": "selected",
        "selected": chosen["cfg"],
        "reference": ref["cfg"],
        "criterion": metric,
    }


def selected_controls(e, split, bundles, base, config, cal, smoke=False):
    """Paired one-update audits and matched 36-update dev trajectories on the chosen config."""
    out = {}
    for depth in ("immediate", "delayed"):
        modes = {
            "selected": config,
            "shuffle": {**config, "shuffle": True},
            "random": {**config, "rule": "random"},
        }
        fits = {mode: {} for mode in modes}
        short = {mode: {} for mode in modes}
        batch = split["dev"][: 1 if smoke else 16]
        readout = split["dev"][len(batch) :]
        for arm in ARMS[:2]:
            folder = attempt(base / "selected_controls" / depth / arm)
            restore_warm(e, base / "warm" / depth, bundles[depth], arm)
            warm = e.state()
            with isolated_rng(e.device, 557):
                groups = e.draw(batch, depth, G, controlled_cap(smoke))
            save(
                folder / "batch.json",
                {
                    "ids": [r["id"] for r in batch],
                    "groups": [[asdict(s) for s in g] for g in groups],
                },
            )

            evaluate_now = partial(
                evaluate,
                e,
                readout,
                depth,
                9157,
                folder,
                g=2 if smoke else G,
                cap=controlled_cap(smoke),
            )
            before = evaluate_now("before")
            for mode, cfg in modes.items():
                e.restore(warm)
                diag = e.update(
                    groups,
                    batch,
                    depth,
                    cfg,
                    cfg.get("rule", "token1" if depth == "immediate" else "entropy"),
                    cal["theta"],
                    [0] if depth == "immediate" else cal["depths"],
                    torch.optim.AdamW(e.params, lr=cfg["lr"], weight_decay=0.01),
                    torch.Generator().manual_seed(777),
                    audit=True,
                )
                after = evaluate_now("post_" + mode)
                short[mode][arm] = {
                    "end": 1,
                    "eval": {"0": before, "1": after},
                    "gradient_audit": diag,
                }
                e.restore(warm)
                # Reuse the completed selected fit. The controls use its identical training/evaluation seeds.
                grid_index = candidates().index(config)
                fitdir = (
                    base / "fits" / str(grid_index) / depth / arm
                    if mode == "selected"
                    else base / "control_fits" / depth / arm / mode
                )
                fits[mode][arm] = controlled_fit(
                    e,
                    split,
                    split["dev"],
                    depth,
                    arm,
                    4,
                    cfg,
                    cal,
                    fitdir,
                    smoke,
                    False,
                )
        out[depth] = {
            mode: {
                "one_update": pair_score(short[mode]),
                "per_mirror": short[mode],
                "training_trajectory": pair_score(fits[mode]),
            }
            for mode in modes
        }
        for mode in ("shuffle", "random"):
            sel = out[depth]["selected"]["training_trajectory"]
            control = out[depth][mode]["training_trajectory"]
            metric = (
                "matched"
                if sel["matched"] is not None and control["matched"] is not None
                else "final"
            )
            out[depth][mode]["selected_vs_control"] = {
                "milestone": metric,
                "abs_D_reduction": abs(control[metric]) - abs(sel[metric])
                if None not in (sel[metric], control[metric])
                else None,
                "pass1_difference": sel["pass1"] - control["pass1"],
            }
    save(base / "selected_control_comparison.json", out)
    return out


def run(root, smoke, factory):
    split = subset(controlled(), smoke)
    base = root / "dev_screen"
    base.mkdir(parents=True, exist_ok=True)
    e = factory(42)
    bundles = {}
    if smoke:
        arm = ARMS[0]
        depth = "delayed"
        e.warm_epoch(
            split["sft"], depth, arm, 4, 1, torch.optim.AdamW(e.params, lr=2e-4)
        )
        cal = calibrate(e, split["dev"], depth, [(arm, e.state())], base, True)
        a = attempt(base / "diagnostics" / depth)
        same_history(e, split["dev"], depth, arm, 4, a, True)
        saved_batch(e, split["dev"], depth, arm, cal, a, True)
        result = {
            "smoke": True,
            "theta": cal["theta"],
            "methods": list(METHODS),
            "status": "smoke_only",
        }
        save(base / "smoke.json", result)
        return result
    for depth in ("delayed", "immediate"):
        f = base / "warm" / depth
        bundles[depth] = warm_bundle(e, split, depth, ARMS[:2], 4, f, smoke)
    policies = []
    for arm in ARMS[:2]:
        restore_warm(e, base / "warm/delayed", bundles["delayed"], arm)
        policies.append((arm, e.state()))
    cal = calibrate(e, split["dev"], "delayed", policies, base, smoke)
    for depth in ("immediate", "delayed"):
        a = attempt(base / "diagnostics" / depth)
        restore_warm(e, base / "warm" / depth, bundles[depth], ARMS[0])
        same_history(e, split["dev"], depth, ARMS[0], 4, a, smoke)
        saved_batch(e, split["dev"], depth, ARMS[0], cal, a, smoke)
    screen = []
    grid = candidates()
    for i, cfg in enumerate(grid):
        scores = {}
        for depth in ("immediate", "delayed"):
            fits = {}
            for arm in ARMS[:2]:
                restore_warm(e, base / "warm" / depth, bundles[depth], arm)
                fits[arm] = controlled_fit(
                    e,
                    split,
                    split["dev"],
                    depth,
                    arm,
                    4,
                    cfg,
                    cal,
                    base / "fits" / str(i) / depth / arm,
                    smoke,
                    False,
                )
            scores[depth] = pair_score(fits)
        screen.append({"cfg": cfg, "depths": scores})
        save(base / "screen.json", screen)
    freeze = select_method(screen)
    freeze.update(
        smoke=smoke,
        dev_ids=[r["id"] for r in split["dev"]],
        theta=cal["theta"],
        depths=cal["depths"],
    )
    if freeze["status"] == "selected":
        selected_controls(e, split, bundles, base, freeze["selected"], cal)
    save(base / "OUR_METHOD.json", freeze)
    return freeze


if __name__ == "__main__":
    entry(__doc__, run)
