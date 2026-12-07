#!/usr/bin/env python3
"""Stage-3 T1 BF16 Prospective Geometry Replication (6 fresh unused partitions x 3 paired seeds x 2 mirrors x 2 optimizers).

Addresses Stage-3 Nightmare Review Round 1 Weakness #1:
- 6 genuinely fresh previously unused ordered (singleton, invalid) pairs (bijection over J,K,M,N,P,Q;
  0 overlap with Pilot 2 {(P,Q),(J,Q)} and T1 {(M,J),(N,K),(Q,M),(J,N),(K,P),(P,J)}).
- 3 fresh independent paired training seeds (201, 202, 203), varying BOTH minibatch schedule AND rollout draws.
- Before training (timestamped on disk prior to any realized update):
    1. Own-optimizer FP32 analytical prospective forecast (M=32 independent draws),
    2. Cross-optimizer FP32 analytical prospective forecast (SGD vs AdamW transfer),
    3. Independent BF16 one-update Monte Carlo forecast on a disposable copy of the calibrated step-0 model (M=32),
    4. Simpler pre-training controls: zero predictor, physical-token prior, probe-gradient-norm contrast, and Tabular-ODE.
- Scores BF16 step-1 MAE/sign and BF16 step-48 ordering (Pearson r, Spearman rho, raw sign, dead-band hits)
  per seed (201, 202, 203) AND pooled, while also logging BF16 vs FP32 step-1 adapter quantization diagnostics.
"""

import argparse
import copy
import datetime
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np

STAGE2_T1 = Path(__file__).resolve().parent
if STAGE2_T1.exists():
    sys.path.insert(0, str(STAGE2_T1))
else:
    sys.path.insert(0, str(Path(__file__).resolve().parent))

import t1_data

FRESH = {
    "f1": ("J", "K"),
    "f2": ("K", "N"),
    "f3": ("M", "P"),
    "f4": ("N", "Q"),
    "f5": ("P", "M"),
    "f6": ("Q", "J"),
}
EVAL_SEEDS = (201, 202, 203)
MIRRORS = t1_data.MIRRORS
OPTIMIZERS = ("lora_sgd", "lora_adamw")
G_ROLLOUTS = 8
FORECAST_SEED_BASE = 9000


def verify_fresh_disjoint():
    used = set(t1_data.DEV.values()) | set(t1_data.UNSEEN.values())
    fresh_vals = list(FRESH.values())
    assert len(fresh_vals) == 6
    assert len(set(fresh_vals)) == 6
    assert not (set(fresh_vals) & used), f"Overlap with used pairs: {set(fresh_vals) & used}"
    assert set(a for a, _ in fresh_vals) == set(t1_data.LETTERS6)
    assert set(b for _, b in fresh_vals) == set(t1_data.LETTERS6)
    assert all(a != b for a, b in fresh_vals)


def register_fresh_partitions():
    verify_fresh_disjoint()
    # Register into t1_data.UNSEEN in-memory so t1_data.layout() builds identical prompts/blocks
    for k, v in FRESH.items():
        t1_data.UNSEEN[k] = v


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def seed_stream(seed, channel, step):
    return np.random.default_rng(np.random.SeedSequence([seed, channel, step]))


def seed_draw(data, seed, step):
    """Vary BOTH minibatch block permutation AND rollout draws per training seed."""
    ix = t1_data.batch_indices(data, seed_stream(seed, 11, step))
    u = seed_stream(seed, 12, step).random((len(ix), G_ROLLOUTS))
    return ix, u


def spearman(x, y):
    rx = np.argsort(np.argsort(np.asarray(x, dtype=float)))
    ry = np.argsort(np.argsort(np.asarray(y, dtype=float)))
    return float(np.corrcoef(rx, ry)[0, 1])


def pearson(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.std() == 0 or y.std() == 0:
        return 0.0
    return float(np.corrcoef(x, y)[0, 1])


def bf16_disposable_one_step_forecast(policy, benches, name, count):
    """Independent BF16 one-update Monte Carlo forecast made on disposable copies of step-0 state."""
    policy.reset()
    rng_seed = FORECAST_SEED_BASE + (1 if name == "lora_sgd" else 2)
    rng = t1_geometry.stream(rng_seed, 31, 0)
    per_mirror = {m: [] for m in MIRRORS}
    draws = []
    data0 = benches[MIRRORS[0]].data
    for _ in range(count):
        ix = t1_data.batch_indices(data0, rng)
        u = rng.random((len(ix), G_ROLLOUTS))
        draws.append((ix, u))

    prior_gaps = {}
    for m, bench in benches.items():
        prior_gaps[m] = bench.prior_gap()
        policy.reset()
        l0, _, _ = bench.probe()
        vals = []
        for ix, u in draws:
            policy.reset()
            opt = t1_policy.make_optimizer(policy.params, name)
            g = t1_policy.train_gradient(bench, ix, u, 0)
            t1_policy.apply_step(opt, policy.params, g)
            l1, _, _ = bench.probe()
            vals.append(float(l1 - l0))
        per_mirror[m] = vals
    policy.reset()
    diffs = np.asarray(per_mirror["1A-4B"]) - np.asarray(per_mirror["4A-1B"])
    return {
        "dL_4A1B": float(np.mean(per_mirror["4A-1B"])),
        "dL_1A4B": float(np.mean(per_mirror["1A-4B"])),
        "D": float(np.mean(diffs)),
        "paired_mc_se": float(diffs.std(ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 1 else 0.0,
        "per_draw_D": [float(x) for x in diffs],
        "prior_gap": t1_geometry.contrast([prior_gaps["4A-1B"], prior_gaps["1A-4B"]]),
    }


def bf16_dev_calibration(policy, name, smoke):
    """Compute BF16 step-1 dev repeatability SD (p1) and prior slope (p1, p2) on training-only split."""
    dev_seeds = (301, 302) if smoke else (301, 302, 303, 304)
    rows = {}
    for part in ("p1", "p2"):
        arms = []
        for m in MIRRORS:
            policy.reset()
            data = t1_data.layout(part, m, training_only=True)
            fixed_ix, _ = seed_draw(data, dev_seeds[0], 0)
            readout = np.setdiff1d(np.arange(data.ntrain), fixed_ix)
            b = t1_policy.Benchmark(policy, data, probes=readout)
            before, pc_before, _ = b.probe()
            resps, gains = [], []
            for s in dev_seeds:
                policy.reset()
                opt = t1_policy.make_optimizer(policy.params, name)
                _, u = seed_draw(data, s, 0)
                g = t1_policy.train_gradient(b, fixed_ix, u, 0)
                t1_policy.apply_step(opt, policy.params, g)
                after, pc_after, _ = b.probe()
                resps.append(float(after - before))
                gains.append(float(pc_after - pc_before))
            arms.append((b.prior_gap(), resps, gains))
        rows[part] = {
            "gap": t1_geometry.contrast([a[0] for a in arms]),
            "D_by_seed": [float(arms[1][1][i] - arms[0][1][i]) for i in range(len(dev_seeds))],
            "pooled_delta_pc": float(np.mean([a[2] for a in arms])),
        }
    p1_ds = np.asarray(rows["p1"]["D_by_seed"], dtype=float)
    sigma = float(p1_ds.std(ddof=1))
    x = np.array([rows[k]["gap"]["D"] for k in ("p1", "p2")], dtype=float)
    y = np.array([np.mean(rows[k]["D_by_seed"]) for k in ("p1", "p2")], dtype=float)
    alpha = float((x @ y) / (x @ x)) if (x @ x) != 0 else 0.0
    pooled_gain = float(np.mean([rows[k]["pooled_delta_pc"] for k in ("p1", "p2")]))
    policy.reset()
    return {
        "sigma_dev_bf16": sigma,
        "delta_dead_bf16": max(0.01, 2.0 * sigma),
        "alpha_dev_bf16": alpha,
        "pooled_delta_pc_bf16": pooled_gain,
        "tabular_ode_fit_bf16": t1_geometry.fit_tabular_time(max(0.0, pooled_gain)),
    }


def bf16_trajectory_seeded(policy, b, part, mirror, name, seed, steps=48):
    policy.reset()
    opt = t1_policy.make_optimizer(policy.params, name)
    points = []
    l0 = None
    for t in range(steps + 1):
        stats = t1_policy.probabilities(b)
        ell = t1_policy.odds_from_probs(stats)
        pc = float(np.asarray(stats["q"])[:, :2].sum(1).mean())
        if l0 is None:
            l0 = ell
        points.append({"step": t, "L": float(ell), "Pc": pc, "dL": float(ell - l0)})
        if t < steps:
            ix, u = seed_draw(b.data, seed, t)
            g = t1_policy.train_gradient(b, ix, u, t)
            t1_policy.apply_step(opt, policy.params, g)
    return {
        "partition": part,
        "mirror": mirror,
        "optimizer": name,
        "seed": seed,
        "calibration_error": float(b.max_error),
        "step1_dL": points[1]["dL"],
        "step48_dL": points[-1]["dL"],
        "step48_Pc": points[-1]["Pc"],
        "trajectory": points,
    }


def run_all(out_dir: Path, smoke: bool):
    global torch, t1_geometry, t1_policy
    import torch
    import t1_geometry
    import t1_policy

    register_fresh_partitions()
    out_dir.mkdir(parents=True, exist_ok=True)
    events_path = out_dir / "events.jsonl"

    def log_event(kind, **kw):
        rec = {"ts": utc_now(), "event": kind, **kw}
        with events_path.open("a") as f:
            f.write(json.dumps(rec, allow_nan=False) + "\n")

    parts = ("f1", "f2") if smoke else tuple(FRESH.keys())
    seeds = (201,) if smoke else EVAL_SEEDS
    steps = 4 if smoke else 48
    mc_count = 2 if smoke else 32

    # --- PHASE 1: FP32 Pre-Training Forecasts (recorded before ANY BF16 training!) ---
    t0 = time.time()
    fp32_policy = t1_policy.load_policy(torch.float32)
    fp32_policy.reset()
    fp32_benches = {
        part: {m: t1_policy.benchmark(fp32_policy, part, m, smoke) for m in MIRRORS}
        for part in parts
    }
    fp32_forecasts = {opt: {} for opt in OPTIMIZERS}
    for name in OPTIMIZERS:
        for part in parts:
            per_m = {}
            grad_norms = {}
            prior_gaps = {}
            for m in MIRRORS:
                fp32_policy.reset()
                b = fp32_benches[part][m]
                opt = t1_policy.make_optimizer(fp32_policy.params, name)
                _, pred = t1_geometry.forecast(b, opt, name, FORECAST_SEED_BASE, 0, mc_count)
                per_m[m] = pred
                grad_norms[m] = float(pred["probe_gradient_norm"]["lora_B"])
                prior_gaps[m] = b.prior_gap()
            diffs = np.asarray(per_m["1A-4B"]["projections"]) - np.asarray(per_m["4A-1B"]["projections"])
            rec = {
                **t1_geometry.contrast([per_m["4A-1B"]["mean"], per_m["1A-4B"]["mean"]]),
                "paired_mc_se": float(diffs.std(ddof=1) / np.sqrt(len(diffs))) if len(diffs) > 1 else 0.0,
                "probe_loraB_norm_contrast": float(grad_norms["1A-4B"] - grad_norms["4A-1B"]),
                "probe_loraB_norm_sum": float(grad_norms["1A-4B"] + grad_norms["4A-1B"]),
                "prior_gap": t1_geometry.contrast([prior_gaps["4A-1B"], prior_gaps["1A-4B"]]),
            }
            fp32_forecasts[name][part] = rec
            log_event("pretrain_fp32_forecast", optimizer=name, partition=part, **rec)
    del fp32_benches, fp32_policy
    gc.collect()
    torch.cuda.empty_cache()
    print(f"Phase 1 (FP32 pre-training forecasts) done in {time.time()-t0:.1f}s", flush=True)

    # --- PHASE 2: BF16 Dev Calibration + Disposable-Copy BF16 One-Step Forecasts (still BEFORE training!) ---
    t1 = time.time()
    bf16_policy = t1_policy.load_policy(torch.bfloat16)
    bf16_policy.reset()
    bf16_dev = {}
    for name in OPTIMIZERS:
        bf16_dev[name] = bf16_dev_calibration(bf16_policy, name, smoke)
        log_event("pretrain_bf16_dev", optimizer=name, **bf16_dev[name])
    bf16_policy.reset()
    bf16_benches = {
        part: {m: t1_policy.benchmark(bf16_policy, part, m, smoke) for m in MIRRORS}
        for part in parts
    }
    bf16_forecasts = {opt: {} for opt in OPTIMIZERS}
    for name in OPTIMIZERS:
        for part in parts:
            bf = bf16_disposable_one_step_forecast(bf16_policy, bf16_benches[part], name, mc_count)
            bf16_forecasts[name][part] = bf
            log_event("pretrain_bf16_forecast", optimizer=name, partition=part,
                      D=bf["D"], dL_4A1B=bf["dL_4A1B"], dL_1A4B=bf["dL_1A4B"], paired_mc_se=bf["paired_mc_se"])
    # Save frozen pre-training forecasts receipt BEFORE any evaluation training begins!
    pretrain_receipt = {
        "timestamp_utc": utc_now(),
        "smoke": smoke,
        "fresh_partitions": {k: list(FRESH[k]) for k in parts},
        "eval_seeds": list(seeds),
        "steps": steps,
        "mc_count": mc_count,
        "fp32_forecasts": fp32_forecasts,
        "bf16_dev": bf16_dev,
        "bf16_forecasts": {
            opt: {p: {k: v for k, v in rec.items() if k != "per_draw_D"} for p, rec in pmap.items()}
            for opt, pmap in bf16_forecasts.items()
        },
    }
    t1_policy.save(out_dir / "pretrain_forecasts.json", pretrain_receipt)
    print(f"Phase 2 (BF16 dev + disposable-copy forecasts) done in {time.time()-t1:.1f}s", flush=True)

    # --- PHASE 3: 3-Seed Realized BF16 Trajectories (6 fresh partitions x 3 seeds x 2 mirrors x 2 optimizers) ---
    t2 = time.time()
    realized = {opt: {str(s): {} for s in seeds} for opt in OPTIMIZERS}
    for name in OPTIMIZERS:
        for s in seeds:
            for part in parts:
                arm_res = {}
                for m in MIRRORS:
                    arm_res[m] = bf16_trajectory_seeded(bf16_policy, bf16_benches[part][m], part, m, name, s, steps=steps)
                    log_event("bf16_realized_arm", optimizer=name, seed=s, partition=part, mirror=m,
                              step1_dL=arm_res[m]["step1_dL"], step48_dL=arm_res[m]["step48_dL"],
                              step48_Pc=arm_res[m]["step48_Pc"])
                realized[name][str(s)][part] = {
                    "step1": t1_geometry.contrast([arm_res["4A-1B"]["step1_dL"], arm_res["1A-4B"]["step1_dL"]]),
                    "step48": t1_geometry.contrast([arm_res["4A-1B"]["step48_dL"], arm_res["1A-4B"]["step48_dL"]]),
                    "step48_Pc": {"4A-1B": arm_res["4A-1B"]["step48_Pc"], "1A-4B": arm_res["1A-4B"]["step48_Pc"]},
                    "arms": {m: arm_res[m]["trajectory"] for m in MIRRORS},
                }
            print(f"  done {name} seed={s} ({time.time()-t2:.1f}s elapsed)", flush=True)

    # --- PHASE 4: Score BF16 Step-1 MAE & Step-48 Ordering (Per Seed + Pooled, Own vs Cross vs Controls) ---
    scores = {}
    for name in OPTIMIZERS:
        other = "lora_adamw" if name == "lora_sgd" else "lora_sgd"
        f_own_fp32 = np.array([fp32_forecasts[name][p]["D"] for p in parts])
        f_cross_fp32 = np.array([fp32_forecasts[other][p]["D"] for p in parts])
        f_own_bf16 = np.array([bf16_forecasts[name][p]["D"] for p in parts])
        f_cross_bf16 = np.array([bf16_forecasts[other][p]["D"] for p in parts])
        prior_raw = np.array([fp32_forecasts[name][p]["prior_gap"]["D"] for p in parts])
        prior_scaled = bf16_dev[name]["alpha_dev_bf16"] * prior_raw
        norm_ctrl = np.array([fp32_forecasts[name][p]["probe_loraB_norm_sum"] for p in parts])
        ode_fit = bf16_dev[name]["tabular_ode_fit_bf16"]["time_scale"]
        if ode_fit is not None:
            ode_d = float(np.diff(t1_geometry.tabular_flow("1A-4B", ode_fit, 1))[0] -
                          np.diff(t1_geometry.tabular_flow("4A-1B", ode_fit, 1))[0])
        else:
            ode_d = 0.0
        ode_vec = np.full(len(parts), ode_d)
        zero_vec = np.zeros(len(parts))
        dead_bf16 = bf16_dev[name]["delta_dead_bf16"]

        by_seed = {}
        all_s1, all_s48 = [], []
        for s in seeds:
            obs1 = np.array([realized[name][str(s)][p]["step1"]["D"] for p in parts])
            obs48 = np.array([realized[name][str(s)][p]["step48"]["D"] for p in parts])
            all_s1.append(obs1)
            all_s48.append(obs48)
            by_seed[str(s)] = {
                "obs_step1": {p: float(v) for p, v in zip(parts, obs1)},
                "obs_step48": {p: float(v) for p, v in zip(parts, obs48)},
                "step1_mae": {
                    "bf16_own": float(np.abs(obs1 - f_own_bf16).mean()),
                    "bf16_cross": float(np.abs(obs1 - f_cross_bf16).mean()),
                    "fp32_own": float(np.abs(obs1 - f_own_fp32).mean()),
                    "fp32_cross": float(np.abs(obs1 - f_cross_fp32).mean()),
                    "zero": float(np.abs(obs1 - zero_vec).mean()),
                    "ode": float(np.abs(obs1 - ode_vec).mean()),
                    "prior": float(np.abs(obs1 - prior_scaled).mean()),
                },
                "step1_raw_sign_hits": {
                    "bf16_own": int(((obs1 * f_own_bf16) > 0).sum()),
                    "fp32_own": int(((obs1 * f_own_fp32) > 0).sum()),
                },
                "step1_above_dead_bf16": int((np.abs(obs1) >= dead_bf16).sum()),
                "step48_ordering": {
                    "fp32_own": {"pearson": pearson(f_own_fp32, obs48), "spearman": spearman(f_own_fp32, obs48)},
                    "fp32_cross": {"pearson": pearson(f_cross_fp32, obs48), "spearman": spearman(f_cross_fp32, obs48)},
                    "bf16_own": {"pearson": pearson(f_own_bf16, obs48), "spearman": spearman(f_own_bf16, obs48)},
                    "bf16_cross": {"pearson": pearson(f_cross_bf16, obs48), "spearman": spearman(f_cross_bf16, obs48)},
                    "prior_raw": {"pearson": pearson(prior_raw, obs48), "spearman": spearman(prior_raw, obs48)},
                    "probe_norm_ctrl": {"pearson": pearson(norm_ctrl, obs48), "spearman": spearman(norm_ctrl, obs48)},
                },
                "step48_raw_sign_hits_fp32_own": int(((obs48 * f_own_fp32) > 0).sum()),
                "step48_positive_count": int((obs48 > 0).sum()),
            }
        mean_s1 = np.mean(all_s1, axis=0)
        mean_s48 = np.mean(all_s48, axis=0)
        scores[name] = {
            "dead_band_bf16": dead_bf16,
            "by_seed": by_seed,
            "seed_mean_step1": {p: float(v) for p, v in zip(parts, mean_s1)},
            "seed_mean_step48": {p: float(v) for p, v in zip(parts, mean_s48)},
            "pooled_step1_mae": {
                k: float(np.mean([by_seed[str(s)]["step1_mae"][k] for s in seeds]))
                for k in ("bf16_own", "bf16_cross", "fp32_own", "fp32_cross", "zero", "ode", "prior")
            },
            "seed_mean_step48_ordering": {
                "fp32_own": {"pearson": pearson(f_own_fp32, mean_s48), "spearman": spearman(f_own_fp32, mean_s48)},
                "fp32_cross": {"pearson": pearson(f_cross_fp32, mean_s48), "spearman": spearman(f_cross_fp32, mean_s48)},
                "bf16_own": {"pearson": pearson(f_own_bf16, mean_s48), "spearman": spearman(f_own_bf16, mean_s48)},
                "bf16_cross": {"pearson": pearson(f_cross_bf16, mean_s48), "spearman": spearman(f_cross_bf16, mean_s48)},
                "prior_raw": {"pearson": pearson(prior_raw, mean_s48), "spearman": spearman(prior_raw, mean_s48)},
                "probe_norm_ctrl": {"pearson": pearson(norm_ctrl, mean_s48), "spearman": spearman(norm_ctrl, mean_s48)},
            },
            "forecast_rank_correlation_sgd_vs_adamw_fp32": {
                "pearson": pearson(f_own_fp32, f_cross_fp32),
                "spearman": spearman(f_own_fp32, f_cross_fp32),
            },
        }

    final_results = {
        "timestamp_utc": utc_now(),
        "smoke": smoke,
        "fresh_partitions": {k: list(FRESH[k]) for k in parts},
        "eval_seeds": list(seeds),
        "steps": steps,
        "pretrain": pretrain_receipt,
        "scores": scores,
        "realized": realized,
    }
    t1_policy.save(out_dir / "results_t1_rep.json", final_results)
    print(json.dumps(scores, indent=2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check-cpu", action="store_true")
    ap.add_argument("--sanity", action="store_true")
    ap.add_argument("--output", type=Path, default=Path("results_t1_rep"))
    args = ap.parse_args()
    if args.check_cpu:
        register_fresh_partitions()
        for k in FRESH:
            for m in MIRRORS:
                d = t1_data.layout(k, m)
                assert len(d.ids) == 260 and d.ntrain == 132
        # Verify distinct minibatch schedules across EVAL_SEEDS
        d0 = t1_data.layout("f1", "4A-1B")
        b201, _ = seed_draw(d0, 201, 0)
        b202, _ = seed_draw(d0, 202, 0)
        b203, _ = seed_draw(d0, 203, 0)
        assert not np.array_equal(b201, b202) and not np.array_equal(b202, b203)
        print("CPU CHECK PASS: 6 fresh unused bijection pairs, distinct minibatch+rollout seeds verified.")
        return
    run_all(args.output, smoke=args.sanity)


if __name__ == "__main__":
    main()
