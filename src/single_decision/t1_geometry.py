"""Prospective displacement and same-draw finite-step diagnostics."""

import copy

import numpy as np
import torch

from t1_data import batch_indices
from t1_policy import (
    G,
    apply_step,
    benchmark,
    make_optimizer,
    objective,
    odds_from_probs,
    probabilities,
    samples,
    train_gradient,
)

MAIN_SEED = 101


def stream(seed, channel, step):
    return np.random.default_rng(np.random.SeedSequence([seed, channel, step]))


def actual_draw(data, seed, step):
    # Repeats change independent rollout randomness, holding the data minibatch fixed.
    ix = batch_indices(data, stream(42, 1, step))
    return ix, stream(seed, 2, step).random((len(ix), G))


@torch.no_grad()
def projected_update(opt, params, loss_grads, probe_grads):
    """Project the next *descent* optimizer step without advancing parameters or moments."""
    derivatives = {
        id(p): (g, j) for p, g, j in zip(params, loss_grads, probe_grads, strict=True)
    }
    out = torch.zeros((), dtype=torch.float64, device=params[0].device)
    for group in opt.param_groups:
        if group.get("maximize") or group.get("amsgrad") or group.get("momentum", 0):
            raise ValueError(
                "Unsupported optimizer configuration for the frozen forecast"
            )
        for p in group["params"]:
            g, j = derivatives[id(p)]
            lr, wd = group["lr"], group["weight_decay"]
            if isinstance(opt, torch.optim.AdamW):
                state = opt.state.get(p, {})
                t = int(state["step"].item()) + 1 if state else 1
                b1, b2 = group["betas"]
                m = (
                    (1 - b1) * g
                    if not state
                    else torch.lerp(state["exp_avg"], g, 1 - b1)
                )
                v = (
                    (1 - b2) * g.square()
                    if not state
                    else state["exp_avg_sq"] * b2 + (1 - b2) * g.square()
                )
                direction = (m / (1 - b1**t)) / (
                    (v / (1 - b2**t)).sqrt() + group["eps"]
                ) + wd * p
            elif isinstance(opt, torch.optim.SGD):
                direction = g + wd * p
            else:
                raise TypeError(type(opt))
            out.add_((j * direction).sum(dtype=torch.float64), alpha=-lr)
    return out.item()


def forecast(bench, opt, name, seed, step, count):
    _, _, j = bench.probe(gradient=True)
    rng = stream(seed, 3, step)
    values = []
    integrated = []
    for _ in range(count):
        ix = batch_indices(bench.data, rng)
        uniforms = rng.random((len(ix), G))
        z = bench.logits(ix)
        if step == 0:
            bench.certify(z, ix)
        loss = -objective(z, bench.groups[ix], samples(z, uniforms))
        g = torch.autograd.grad(
            loss, bench.policy.params, retain_graph=name == "lora_sgd"
        )
        values.append(projected_update(opt, bench.policy.params, g, j))
        # Also integrate out the G rollouts exactly for linear SGD, conditional on these same blocks.
        if name == "lora_sgd":
            expected_loss = -objective(z, bench.groups[ix])
            g = torch.autograd.grad(expected_loss, bench.policy.params)
            integrated.append(projected_update(opt, bench.policy.params, g, j))
    norms = {}
    for group in ("lora_A", "lora_B"):
        sq = sum(
            x.square().sum(dtype=torch.float64).item()
            for (n, _), x in zip(bench.policy.named, j)
            if group in n
        )
        norms[group] = sq**0.5
    return j, {
        "mean": float(np.mean(values)),
        "se": float(np.std(values, ddof=1) / np.sqrt(count)),
        "projections": values,
        "probe_gradient_norm": norms,
        "sgd_exact_7_over_8": integrated,
    }


def forks(bench, opt, grads, j, initial_L):
    """Use native optimizer steps for the finite differences and the analytic map for the tangent."""
    params = bench.policy.params
    saved = [p.detach().clone() for p in params]
    moments = copy.deepcopy(opt.state_dict())
    tangent = projected_update(opt, params, grads, j)
    base_lr = opt.param_groups[0]["lr"]
    results = []
    try:
        for fraction in (1.0, 0.5, 0.25):
            with torch.no_grad():
                for p, x in zip(params, saved):
                    p.copy_(x)
            opt.load_state_dict(copy.deepcopy(moments))
            for group in opt.param_groups:
                group["lr"] *= fraction
            apply_step(opt, params, grads)
            observed = bench.probe()[0] - initial_L
            predicted = fraction * tangent
            results.append(
                {
                    "fraction": fraction,
                    "lr": base_lr * fraction,
                    "observed": observed,
                    "tangent": predicted,
                    "error_per_step": abs(observed - predicted) / (base_lr * fraction),
                }
            )
    finally:
        with torch.no_grad():
            for p, x in zip(params, saved):
                p.copy_(x)
        opt.load_state_dict(moments)
    return results


def tabular_trajectory(mirror, time_scale, steps):
    """Return (log odds, correctness) at each frozen time increment, including the 7/8 group factor."""
    groups = np.array(([0] * 4 + [1, 2]) if mirror == "4A-1B" else ([1] * 4 + [0, 2]))
    p = np.array([(0.30 if g == 2 else 0.35) / sum(groups == g) for g in groups])
    z = np.log(p)

    def probs(x):
        y = np.exp(x - x.max())
        return y / y.sum()

    def gradient(x):
        q = probs(x)
        reward = groups != 2
        return q * (reward - q @ reward)

    def odds(x):
        q = probs(x)
        return np.log(q[groups == 0].sum() / q[groups == 1].sum())

    if not np.isfinite(time_scale) or time_scale < 0:
        raise ValueError("Expected finite nonnegative tabular time")

    def state(z):
        return (float(odds(z)), float(probs(z)[groups != 2].sum()))

    result = [state(z)]
    interval = time_scale * (G - 1) / G
    elapsed = 0.0
    for step in range(1, steps + 1):
        target_time = step * interval
        while elapsed < target_time:
            h = min(target_time - elapsed, 0.0625 * (1 + elapsed))
            k1 = gradient(z)
            k2 = gradient(z + h * k1 / 2)
            k3 = gradient(z + h * k2 / 2)
            k4 = gradient(z + h * k3)
            z += h * (k1 + 2 * k2 + 2 * k3 + k4) / 6
            elapsed += h
        result.append(state(z))
    return np.array(result)


def tabular_flow(mirror, time_scale, steps):
    return tabular_trajectory(mirror, time_scale, steps)[:, 0]


def fit_tabular_time(gain):
    """Invert the forward RK4 correctness gain on the common calibrated initial simplex."""
    if not np.isfinite(gain):
        raise ValueError("Nonfinite development correctness gain")

    def gain_at(t):
        pc = tabular_trajectory("4A-1B", t, 1)[:, 1]
        return float(pc[1] - pc[0])

    if gain < 0 or gain + 0.7 >= 1.0:
        return {
            "status": "no_forward_match",
            "time_scale": None,
            "matched_delta_pc": None,
        }
    if gain == 0:
        return {"status": "matched", "time_scale": 0.0, "matched_delta_pc": 0.0}
    lo, hi = 0.0, 1.0
    while gain_at(hi) < gain:
        hi *= 2.0
    for _ in range(60):
        mid = (lo + hi) / 2
        if gain_at(mid) < gain:
            lo = mid
        else:
            hi = mid
    return {"status": "matched", "time_scale": hi, "matched_delta_pc": gain_at(hi)}


def contrast(values):
    a, b = values
    return {"dL_4A1B": float(a), "dL_1A4B": float(b), "D": float(b - a)}


def trajectory(policy, part, mirror, name, run, smoke, steps=48):
    policy.reset()
    b = benchmark(policy, part, mirror, smoke)
    opt = make_optimizer(policy.params, name)
    points = []
    for t in range(steps + 1):
        stats = probabilities(b)
        ell = odds_from_probs(stats)
        pc = float(np.asarray(stats["q"])[:, :2].sum(1).mean())
        points.append(
            {
                "step": t,
                "L": ell,
                "Pc": pc,
                "dL": ell - (points[0]["L"] if points else ell),
            }
        )
        run.record(
            "bf16",
            partition=part,
            mirror=mirror,
            optimizer=name,
            probe_ids=[b.data.ids[i] for i in b.probes],
            **points[-1],
            **stats,
        )
        if t < steps:
            ix, u = actual_draw(b.data, MAIN_SEED, t)
            draw = {}
            grad = train_gradient(b, ix, u, t, audit=draw)
            run.record(
                "training_draw",
                partition=part,
                mirror=mirror,
                optimizer=name,
                step=t,
                **draw,
            )
            apply_step(opt, policy.params, grad)
    run.record(
        "calibration",
        precision="bf16_backbone",
        partition=part,
        mirror=mirror,
        optimizer=name,
        max_error=b.max_error,
        train_prompts=b.data.ntrain,
        probes=len(b.probes),
    )
    return points
