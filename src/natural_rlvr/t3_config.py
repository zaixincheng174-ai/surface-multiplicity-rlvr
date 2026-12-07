"""Frozen experimental models, budgets and transferable development choices."""

import json
import math
from t3_data import INPUT, GSM, manifests

MODELS = {
    "t3": ("Qwen/Qwen2.5-1.5B-Instruct", "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"),
    "t4": ("unsloth/Llama-3.2-3B-Instruct", "006f5dcd1393c3add266de40994ba96225e9689d"),
}
TARGET_MODULES = [
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
]
SEEDS = (201, 202, 203)
VANILLA = {"method": "vanilla", "lr": 2e-5}
G = 8
CAP = 256
PROMPTS = 16
EVAL_SEQUENCES = 256
SCREEN_BUDGET = 262144
FIT_BUDGET = 1572864


MIN_HEADROOM = 4 * 2**30
T4_GATE_SECONDS = 1200
UPDATE_METHODS = ("kl", "entropy", "invpi")


def llama_competent(correct, samples):
    return samples == 128 and isinstance(correct, int) and 20 <= correct <= 115


def prompt_limits(widths):
    from t3_data import SPLITS

    if set(widths) != set(SPLITS) or not all(
        type(v) is int and v > 0 for v in widths.values()
    ):
        raise ValueError("Incomplete per-split chat widths")
    return max(widths.values())


def resource_evidence(report):
    phases = report.get("phases", {})
    widths = report.get("max_prompt_tokens_by_split", {})
    try:
        width = prompt_limits(widths)
    except ValueError:
        return False
    full = PROMPTS * G * CAP
    free = phases.get("free", {}).get("tokens", 0)
    checks = {
        "full_generation": full,
        "reft_generation": full,
        "evaluation": EVAL_SEQUENCES * CAP,
        "eval_kl": G * CAP,
        **{m + "_update": full for m in UPDATE_METHODS},
    }
    if report.get("max_prompt_tokens") != width or not 0 < free <= full:
        return False
    if not all(
        phases.get(k, {}).get("tokens") == n and phases[k].get("prompt_width") == width
        for k, n in checks.items()
    ):
        return False
    if not all(
        phases.get("ordinary_" + m + "_update", {}).get("tokens") == free
        for m in UPDATE_METHODS
    ):
        return False
    if report.get("phase") == "t3a":
        try:
            llama_width = prompt_limits(
                report.get("llama_max_prompt_tokens_by_split", {})
            )
        except ValueError:
            return False
        llama = phases.get("llama_rubric_eval", {})
        if (
            llama.get("prompt_width") != llama_width
            or llama.get("tokens") != EVAL_SEQUENCES * CAP
        ):
            return False
    return all(
        p.get("headroom_bytes", 0) >= MIN_HEADROOM
        and 0 < p["peak_reserved_bytes"] < p["device_bytes"]
        and math.isfinite(p["seconds"])
        and p["seconds"] > 0
        for p in phases.values()
    )


def our_config():
    frozen = json.loads((INPUT / "OUR_METHOD.json").read_text())
    if (
        frozen["status"] != "selected"
        or frozen["smoke"]
        or frozen["selected"] != {"method": "invpi_mean", "lr": 2e-5, "tau": 0.05}
    ):
        raise ValueError("Expected the production T2 selection")
    return frozen["selected"]


def configs():
    grid = [
        {"method": m, "lr": lr}
        for m in ("vanilla", "grpo_std")
        for lr in (1e-5, 2e-5, 4e-5)
    ]
    for m, values in (
        ("kl", (0.01, 0.04, 0.1)),
        ("entropy", (0.005, 0.02, 0.05)),
        ("ucpo", (0.1, 0.5, 0.9)),
    ):
        grid.extend({"method": m, "lr": 2e-5, "coef": v} for v in values)
    return grid + [
        {"method": "reft", "lr": 2e-5, "k": k, "n": n}
        for k, n in ((2, 8), (4, 8), (4, 16))
    ]


def load_freezes(folder, *, budget=SCREEN_BUDGET, dev_ids=None, cap=CAP, group=G):
    theta = json.loads((folder / "theta_nat.json").read_text())
    best = json.loads((folder / "BEST_BASELINE.json").read_text())
    ids = (
        dev_ids
        if dev_ids is not None
        else [f"{GSM}/train/{i}" for i in manifests()["dev_select"]]
    )
    if any(
        x.get("source") != "dev_select"
        or x.get("model") != list(MODELS["t3"])
        or x.get("dev_ids") != ids
        for x in (theta, best)
    ):
        raise ValueError("Expected matching Qwen GSM8K dev freezes")
    if (
        theta["window"] != 128
        or theta.get("max_new_tokens") != cap
        or theta.get("group_size") != group
        or theta["base"]["rollouts"] != len(ids) * group
        or not math.isfinite(theta["theta"])
        or theta["theta"] < 0
        or best["budget"] != budget
        or best["selected"] not in configs()
    ):
        raise ValueError("Invalid transferred threshold or baseline")
    return theta, best


def select(rows):
    if [r["config"] for r in rows] != configs() or len(
        {r["training_tokens"] for r in rows}
    ) != 1:
        raise ValueError("Incomplete or unmatched baseline grid")
    ref = next(r for r in rows if r["config"] == VANILLA)
    allowed = [
        r for r in rows if r["dev"]["pass1"] >= ref["dev"]["pass1"] - 0.02 - 1e-12
    ]
    # The frozen config order breaks any remaining exact ties.
    chosen = max(allowed, key=lambda r: (r["dev"]["pass8"], r["dev"]["pass1"]))
    return dict(
        selected=chosen["config"],
        dev=chosen["dev"],
        reference=ref["config"],
        reference_pass1=ref["dev"]["pass1"],
        budget=chosen["training_tokens"],
        eligible=len(allowed),
    )
