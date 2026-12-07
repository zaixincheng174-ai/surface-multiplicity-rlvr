"""Frozen five-seed controlled matrix, paired execution decomposition and T2 spending gate."""

import math

from t2_data import ARMS, SEEDS, controlled, matrix
from t2_runtime import entry, read, save
from t2_train import controlled_fit, pair_score, restore_warm, subset, warm_bundle


def covered_contrast(pair):
    """Additive decomposition of log odds on the five forced-marker cells."""
    arms = {}
    for arm, fit in pair.items():
        ds = fit["decomposition"]
        if any(
            not all(
                math.isfinite(d[k])
                for k in ("initial", "final", "selection", "execution")
            )
            or min(d["initial"], d["final"]) <= 0
            for d in ds.values()
        ):
            return None
        factors = {
            m: (
                (math.log(d["final"]) - math.log(d["initial"]))
                / (d["final"] - d["initial"])
                if d["final"] != d["initial"]
                else 1 / d["initial"]
            )
            for m, d in ds.items()
        }
        arms[arm] = {
            k: factors["A"] * ds["A"][k] - factors["B"] * ds["B"][k]
            for k in ("selection", "execution")
        }
    paired = {
        k: arms[ARMS[1]][k] - arms[ARMS[0]][k] for k in ("selection", "execution")
    }
    return paired if all(map(math.isfinite, paired.values())) else None


def gate(rows):
    if {r["seed"] for r in rows} != set(SEEDS) or len(rows) != 5:
        raise ValueError("All five paired seeds required")
    hits = sum(r["final"] is not None and r["final"] > 0 for r in rows)

    def defined(row):
        c = row.get("forced_marker_swap_components")
        return isinstance(c, dict) and all(
            isinstance(c.get(k), (int, float)) and math.isfinite(c[k])
            for k in ("selection", "execution")
        )

    undefined = [r["seed"] for r in rows if not defined(r)]
    measured = all(r["assay_complete"] for r in rows)
    return {
        "seed_effects": [
            r
            if defined(r)
            else {
                **r,
                "forced_marker_swap_components": None,
                "free_contrast_minus_five_marker_contribution": None,
            }
            for r in rows
        ],
        "positive": int(hits),
        "denominator": 5,
        "direction_pass": hits >= 4,
        "assay_complete": measured,
        "paired_decomposition_measured": measured and not undefined,
        "undefined_component_seeds": undefined,
        "finite_paired_components": not undefined,
        "pass_gate": hits >= 4 and measured and not undefined,
        "parity_qualified_seeds": sum(r["parity"] for r in rows),
        "parity_qualified_positive_seeds": sum(
            r["parity"] and r["final"] is not None and r["final"] > 0 for r in rows
        ),
    }


def run(root, smoke, factory):
    if smoke:
        cfg = {"method": "raw_branch_loo", "lr": 2e-5, "tau": 0.03}
        freeze = {
            "status": "smoke_only",
            "smoke": True,
            "selected": cfg,
            "reference": {"method": "vanilla", "lr": 2e-5, "tau": 0.03},
            "theta": 1.0,
            "depths": [0],
        }
    else:
        freeze = read(root / "dev_screen/OUR_METHOD.json")
        if freeze["smoke"] or freeze["status"] != "selected":
            raise ValueError("Full controlled development freeze required")
        if freeze["dev_ids"] != [r["id"] for r in controlled()["dev"]]:
            raise ValueError(
                "Selection IDs do not match the controlled development split"
            )
        if freeze["selected"]["method"] == "vanilla":
            raise ValueError("Selected intervention must be distinct from vanilla")
    data = subset(controlled(), smoke)
    path = root / "main_5seed"
    path.mkdir(parents=True, exist_ok=True)
    fits = {}
    summaries = {}
    seed_effects = []
    plan = matrix() if not smoke else [(101, "delayed", "4A-1B", "selected")]
    for s in sorted({x[0] for x in plan}):
        singleton = s - 101
        e = factory(s)
        for depth in ("immediate", "delayed"):
            block = [
                (arm, method)
                for seed, d, arm, method in plan
                if seed == s and d == depth
            ]
            if not block:
                continue
            arms = list(dict.fromkeys(arm for arm, _ in block))
            warm_dir = path / "warm" / str(s) / depth
            warm = warm_bundle(e, data, depth, arms, singleton, warm_dir, smoke)
            for arm, method in block:
                restore_warm(e, warm_dir, warm, arm)
                f = path / "fits" / str(s) / depth / arm / method
                fit = controlled_fit(
                    e,
                    data,
                    data["test"],
                    depth,
                    arm,
                    singleton,
                    freeze["reference"] if method == "vanilla" else freeze["selected"],
                    freeze,
                    f,
                    smoke,
                    True,
                    warm_checkpoint=str(
                        (warm_dir / warm["arms"][arm]["checkpoint"]).relative_to(path)
                    ),
                    shared_step0=f.parent / "vanilla"
                    if method == "selected" and not smoke
                    else None,
                )
                fits[s, depth, arm, method] = fit
            for method in ("vanilla", "selected"):
                if not all((s, depth, arm, method) in fits for arm in ARMS[:2]):
                    continue
                pair = {a: fits[s, depth, a, method] for a in ARMS[:2]}
                d = pair_score(pair)
                d.update(
                    seed=s,
                    singleton=singleton,
                    parity=all(
                        warm["arms"][a]["parity"]["pass_gate"]
                        and warm["arms"][a]["parity"]["all_assigned_observed"]
                        for a in pair
                    ),
                    assay_complete=all(
                        set(f["decomposition"]) == {"A", "B"}
                        and f["assay_cells"] == 5 * len(data["test"])
                        and f["assay_k"] == (1 if smoke else 4)
                        for f in pair.values()
                    ),
                    decomposition={a: f["decomposition"] for a, f in pair.items()},
                    forced_marker_swap_components=covered_contrast(pair),
                )
                c = d["forced_marker_swap_components"]
                d["free_contrast_minus_five_marker_contribution"] = (
                    d["final"] - sum(c.values())
                    if d["final"] is not None and c is not None
                    else None
                )
                d["interpretation"] = (
                    "parity-qualified" if d["parity"] else "SFT-conditioned"
                )
                summaries[f"{s}/{depth}/{method}"] = d
                if method == "vanilla" and depth == "immediate":
                    seed_effects.append(d)
    result = {
        "smoke": smoke,
        "fit_count": len(fits),
        "shared_step0_assays": [
            {
                "seed": s,
                "depth": depth,
                "mirror": arm,
                "source": "vanilla",
                "consumer": method,
                "warm_checkpoint": f["plan"]["warm_checkpoint"],
            }
            for (s, depth, arm, method), f in fits.items()
            if f["plan"].get("step0_source")
        ],
        "plan": plan,
        "comparisons": summaries,
        "gate": None if smoke else gate(seed_effects),
        "method": freeze["selected"],
    }
    assert smoke or len(fits) == 45
    save(path / "results.json", result)
    return result


if __name__ == "__main__":
    entry(__doc__, run)
