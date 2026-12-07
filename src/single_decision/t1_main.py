"""T1 development freeze, prospective/realized local law, and separate BF16 horizon."""

import copy
import gc
import itertools

import numpy as np
import torch

from t1_data import DEV, MIRRORS, UNSEEN, check_data, layout
from t1_geometry import (
    MAIN_SEED,
    actual_draw,
    contrast,
    fit_tabular_time,
    forecast,
    forks,
    tabular_flow,
    trajectory,
)
from t1_policy import (
    OPTIMIZERS,
    Benchmark,
    Run,
    apply_step,
    benchmark,
    cli,
    deadline,
    load_policy,
    make_optimizer,
    save,
    train_gradient,
)

DEV_SEEDS = (201, 202, 203, 204)


def freeze_dev(policy, name, run):
    rows = {}
    for part in DEV:
        arms = []
        for mirror in MIRRORS:
            policy.reset()
            data = layout(part, mirror, training_only=True)
            fixed_ix, _ = actual_draw(data, DEV_SEEDS[0], 0)
            readout = np.setdiff1d(np.arange(data.ntrain), fixed_ix)
            b = Benchmark(policy, data, probes=readout)
            before, pc_before, _ = b.probe()
            responses = []
            gains = []
            for seed in DEV_SEEDS:
                policy.reset()
                opt = make_optimizer(policy.params, name)
                ix, u = actual_draw(data, seed, 0)
                assert np.array_equal(ix, fixed_ix)
                grads = train_gradient(b, ix, u, 0)
                apply_step(opt, policy.params, grads)
                after, pc_after, _ = b.probe()
                responses.append(after - before)
                gains.append(pc_after - pc_before)
            arms.append((b.prior_gap(), responses, gains))
        rows[part] = {
            "update_ids": [data.ids[i] for i in fixed_ix],
            "readout_ids": [data.ids[i] for i in readout],
            "gap": contrast([a[0] for a in arms]),
            "seeds": {
                str(seed): {
                    **contrast([a[1][i] for a in arms]),
                    "delta_pc": {m: a[2][i] for m, a in zip(MIRRORS, arms)},
                }
                for i, seed in enumerate(DEV_SEEDS)
            },
            "pooled_delta_pc": float(np.mean([a[2] for a in arms])),
        }
    sample = lambda part: np.array([v["D"] for v in rows[part]["seeds"].values()])
    sigma = float(sample("p1").std(ddof=1))
    x = np.array([v["gap"]["D"] for v in rows.values()])
    y = np.array([sample(k).mean() for k in rows])
    if x @ x == 0:
        raise ValueError("The two development logit gaps do not identify a prior slope")
    pooled_gain = float(np.mean([row["pooled_delta_pc"] for row in rows.values()]))
    frozen = {
        "dev": rows,
        "pooled_delta_pc": pooled_gain,
        "tabular_ode_fit": fit_tabular_time(pooled_gain),
        "sigma_dev": sigma,
        "delta_dead": max(0.01, 2 * sigma),
        "alpha_dev": float((x @ y) / (x @ x)),
        "regression": "through origin, equal weight per partition",
    }
    run.record("freeze_dev", optimizer=name, **frozen)
    return frozen


def local_experiment(policy, part, name, run, smoke):
    policy.reset()
    benches = {m: benchmark(policy, part, m, smoke) for m in MIRRORS}
    if smoke and policy.device.type == "cuda":
        bench = benches[MIRRORS[0]]
        torch.cuda.synchronize(policy.device)
        base = torch.cuda.memory_allocated(policy.device)
        torch.cuda.reset_peak_memory_stats(policy.device)
        bench.probe()
        torch.cuda.synchronize(policy.device)
        run.record(
            "probe_memory",
            probes=len(bench.probes),
            physical_batch=16,
            baseline_bytes=base,
            peak_bytes=torch.cuda.max_memory_allocated(policy.device),
            gradient=False,
        )
    arms = {m: {"steps": [], "gap": bench.prior_gap()} for m, bench in benches.items()}

    def restore(mirror, step):
        policy.reset()
        opt = make_optimizer(policy.params, name)
        if step:
            state = torch.load(
                run.path / f"{part}_{name}_{mirror}_step1.pt",
                map_location=policy.device,
                weights_only=True,
            )
            with torch.no_grad():
                for param, saved in zip(policy.params, state["adapter"], strict=True):
                    param.copy_(saved)
            opt.load_state_dict(state["optimizer"])
        return opt

    for t in (0, 1):
        pending = {}
        for m, bench in benches.items():
            opt = restore(m, t)
            initial, pc, _ = bench.probe()
            j, pred = forecast(bench, opt, name, MAIN_SEED, t, 2 if smoke else 32)
            pending[m] = (initial, pc, j, pred)
        predictions = [pending[m][3] for m in MIRRORS]
        differences = np.subtract(
            predictions[1]["projections"], predictions[0]["projections"]
        )
        run.record(
            "prospective_pair",
            partition=part,
            optimizer=name,
            step=t,
            mirrors=dict(zip(MIRRORS, predictions)),
            **contrast([v["mean"] for v in predictions]),
            paired_mc_se=float(differences.std(ddof=1) / np.sqrt(len(differences))),
        )
        # Both mirror forecasts are on disk before sampling either realized training update.
        for m, bench in benches.items():
            opt = restore(m, t)
            initial, pc, j, pred = pending[m]
            ix, u = actual_draw(bench.data, MAIN_SEED, t)
            draw = {}
            g = train_gradient(bench, ix, u, t, audit=draw)
            halving = forks(bench, opt, g, j, initial)
            apply_step(opt, policy.params, g)
            end, pc_end, _ = bench.probe()
            if t == 0:
                torch.save(
                    {
                        "adapter": [p.detach() for p in policy.params],
                        "optimizer": opt.state_dict(),
                    },
                    run.path / f"{part}_{name}_{m}_step1.pt",
                )
            row = {
                "forecast": pred,
                "forks": halving,
                "observed": end - initial,
                "L_start": initial,
                "L_end": end,
                "Pc_start": pc,
                "Pc_end": pc_end,
                "draw": draw,
                "full_step_replay_error": (end - initial) - halving[0]["observed"],
            }
            arms[m]["steps"].append(row)
            arms[m]["calibration_error"] = bench.max_error
            run.record(
                "realized",
                partition=part,
                mirror=m,
                optimizer=name,
                step=t,
                **{k: v for k, v in row.items() if k != "forecast"},
            )
    return [arms[m] for m in MIRRORS]


def local_pair(arms, alpha, time_scale):
    gap = contrast([arm["gap"] for arm in arms])["D"]
    ode = (
        [tabular_flow(m, time_scale, 2) for m in MIRRORS]
        if time_scale is not None
        else None
    )
    rows = []
    for t in (0, 1):
        a, b = [arm["steps"][t] for arm in arms]
        boot = np.array(b["forecast"]["projections"]) - np.array(
            a["forecast"]["projections"]
        )
        f = contrast([v["forecast"]["mean"] for v in (a, b)])
        observed = contrast([v["observed"] for v in (a, b)])
        halvings = []
        for x, y in zip(a["forks"], b["forks"]):
            obs = contrast([x["observed"], y["observed"]])
            tan = contrast([x["tangent"], y["tangent"]])
            halvings.append(
                {
                    "lr": x["lr"],
                    "observed": obs,
                    "draw": tan,
                    "error_per_step": abs(obs["D"] - tan["D"]) / x["lr"],
                }
            )
        rows.append(
            {
                "prospective": f,
                "mc_se": float(boot.std(ddof=1) / np.sqrt(len(boot))),
                "observed": observed,
                "tabular_ode": float(np.diff(ode[1])[t] - np.diff(ode[0])[t])
                if ode is not None
                else None,
                "physical_prior": alpha * gap,
                "halving": halvings,
            }
        )
        if a["forecast"]["sgd_exact_7_over_8"]:
            x, y = [np.asarray(v["forecast"]["sgd_exact_7_over_8"]) for v in (a, b)]
            rows[-1]["sgd_integrated_actions"] = {
                "forecast": contrast([x.mean(), y.mean()]),
                "paired_mc_se": float((y - x).std(ddof=1) / np.sqrt(len(x))),
            }
    return rows


def sign_score(predicted, obs, delta):
    hits = (abs(obs) >= delta) & (predicted != 0) & (np.sign(obs) == np.sign(predicted))
    has_both = bool((obs[hits] > 0).any() and (obs[hits] < 0).any())
    return {
        "hits": int(hits.sum()),
        "denominator": len(obs),
        "hit_mask": hits.tolist(),
        "raw_nonzero_sign_hits": int(((predicted * obs) > 0).sum()),
        "raw_sign_accuracy": float(((predicted * obs) > 0).mean()),
        "both_signs_correct": has_both,
        "sign_accuracy": float(hits.mean()),
    }


def score(rows, delta):
    obs = np.array([r["observed"]["D"] for r in rows])
    pred = np.array([r["prospective"]["D"] for r in rows])
    result = sign_score(pred, obs, delta)
    errors = {"prospective": float(abs(obs - pred).mean())}
    for key in ("physical_prior", "tabular_ode"):
        vals = [r[key] for r in rows]
        errors[key] = (
            None if None in vals else float(abs(obs - np.asarray(vals)).mean())
        )
    result.update(
        mae=errors,
        beats_both=errors["tabular_ode"] is not None
        and errors["prospective"]
        < min(errors["physical_prior"], errors["tabular_ode"]),
    )
    return result


def endpoint_score(predicted, observed, delta):
    pred, obs = np.asarray(predicted, dtype=float), np.asarray(observed, dtype=float)

    def pearson(x, y):
        if np.all(x == x[0]) or np.all(y == y[0]):
            return None
        x = x - x.mean()
        y = y - y.mean()
        norm = np.linalg.norm(x) * np.linalg.norm(y)
        return float(np.clip((x @ y) / norm, -1.0, 1.0)) if norm else None

    def ranks(x):
        _, idx, counts = np.unique(x, return_inverse=True, return_counts=True)
        return (counts.cumsum() - (counts + 1) / 2)[idx]

    return {
        **sign_score(pred, obs, delta),
        "pearson": pearson(pred, obs),
        "spearman": pearson(ranks(pred), ranks(obs)),
    }


def run_main(run, smoke, factory=load_policy):
    # Smoke uses development partitions exclusively and never emits a six-partition decision.
    names = ("lora_adamw",) if smoke else OPTIMIZERS
    parts = ["p1"] if smoke else list(UNSEEN)
    fp = factory(torch.float32)
    initial = copy.deepcopy(fp.initial)
    frozen = {name: freeze_dev(fp, name, run) for name in names}
    save(run.path / "development_freeze.json", frozen)
    result = {}
    for name in names:
        arms_by_part = result[name] = {}
        for part in parts:
            arms = local_experiment(fp, part, name, run, smoke)
            local = local_pair(
                arms,
                frozen[name]["alpha_dev"],
                frozen[name]["tabular_ode_fit"]["time_scale"],
            )
            arms_by_part[part] = {"arms": dict(zip(MIRRORS, arms)), "local": local}
            save(run.path / "local_results.json", result)
    del fp
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    bf = factory(torch.bfloat16)
    bf.initial = initial
    scores = {}
    for name in names:
        horizon = []
        for part in parts:
            traces = [
                trajectory(bf, part, m, name, run, smoke, 2 if smoke else 48)
                for m in MIRRORS
            ]
            paired = [
                {"step": a["step"], **contrast([a["dL"], b["dL"]])}
                for a, b in zip(*traces)
            ]
            entry = result[name][part]
            entry["bf16"] = {"arms": dict(zip(MIRRORS, traces)), "paired": paired}
            horizon.append((entry["local"][0]["prospective"]["D"], paired[-1]["D"]))
        if not smoke:
            delta = frozen[name]["delta_dead"]
            tables = {}
            for t in (0, 1):
                rows = [result[name][p]["local"][t] for p in parts]
                table = score(rows, delta)
                decreases = [
                    all(
                        x["error_per_step"] > y["error_per_step"]
                        for x, y in zip(r["halving"], r["halving"][1:])
                    )
                    for r in rows
                ]
                by_arm = {}
                for p in parts:
                    by_arm[p] = {}
                    for m in MIRRORS:
                        forks_ = result[name][p]["arms"][m]["steps"][t]["forks"]
                        by_arm[p][m] = all(
                            x["error_per_step"] > y["error_per_step"]
                            for x, y in itertools.pairwise(forks_)
                        )
                table.update(
                    halving_contrast_strict=dict(zip(parts, decreases)),
                    halving_arm_strict=by_arm,
                    passes=table["hits"] >= 5
                    and table["beats_both"]
                    and all(all(m.values()) for m in by_arm.values()),
                )
                tables[f"{t}_to_{t + 1}"] = table
            pred, obs = zip(*horizon)
            tables["step0_forecast_vs_bf16_step48"] = {
                "partition_order": parts,
                "step0_forecast": list(pred),
                "observed_D48": list(obs),
                **endpoint_score(pred, obs, delta),
            }
            scores[name] = tables
    save(
        run.path / "results.json",
        {"smoke": smoke, "development": frozen, "partitions": result, "scores": scores},
    )


if __name__ == "__main__":
    args = cli(__doc__)
    if args.check_data:
        print(check_data())
    else:
        with deadline(args.sanity):
            run_main(Run(args.output, "main", args.sanity), args.sanity)
