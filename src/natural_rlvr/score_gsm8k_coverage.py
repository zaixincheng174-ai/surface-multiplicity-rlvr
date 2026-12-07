#!/usr/bin/env python3
"""Generate official adjudicated GSM8K-150 labels, invoke t3_inference.py, and compute all §7.5 sensitivity analyses."""

import json
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import t3_inference

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
BASE = REPO_ROOT / "results/annotation"
T3B_MAIN = REPO_ROOT / "results/t3_t4/t3b_eval"
T4_MAIN = REPO_ROOT / "results/t3_t4/t4_eval"
PYTHON = sys.executable
T3_INF = str(Path(__file__).resolve().parent / "t3_inference.py")

FAMILIES = {"F1", "F2", "F3", "F4", "F5", "F6"}
# §3.3 coarse partition: {F1}, {F2, F4}, {F3}, {F5}, {F6}
COARSE = {
    "F1": "F1", "F2": "F24", "F4": "F24",
    "F3": "F3", "F5": "F5", "F6": "F6",
    "UNS": "UNS", "AMB": "AMB", "UNC": "UNC",
}


def compute_custom_cov(main_dir: Path, label_sets_by_fit: dict, problem_subset=None, supported_set=FAMILIES):
    fits = []
    for seed in t3_inference.SEEDS:
        for arm in t3_inference.ARMS:
            rows = [json.loads(l) for l in (main_dir / str(seed) / arm / "gsm8k_150_eval.jsonl").read_text().splitlines() if l.strip()]
            lmap = label_sets_by_fit[(seed, arm)]
            groups = defaultdict(set)
            all_pids = set()
            for r in rows:
                pid = r["problem_id"]
                if problem_subset is not None and pid not in problem_subset:
                    continue
                all_pids.add(pid)
                if r["verified_reward"]:
                    for code in lmap[(pid, r["rollout_index"])]:
                        if code in supported_set:
                            groups[pid].add(code)
            cov = sum(1 for pid in all_pids if len(groups[pid]) >= 2) / len(all_pids)
            fits.append(dict(seed=seed, arm=arm, eval={"gsm8k_150": {"coverage8": cov}}))
    return dict(
        fits=fits,
        paired=t3_inference.paired(fits, tasks=["gsm8k_150"], metrics=["coverage8"]),
    )


def summarize_result(res: dict):
    by_arm = defaultdict(list)
    for f in res["fits"]:
        by_arm[f["arm"]].append(f["eval"]["gsm8k_150"]["coverage8"])
    means = {arm: sum(vals) / len(vals) for arm, vals in by_arm.items()}
    return {
        "arm_means": means,
        "by_seed": {f"{f['seed']}_{f['arm']}": f["eval"]["gsm8k_150"]["coverage8"] for f in res["fits"]},
        "paired": res["paired"]["gsm8k_150"],
    }


def main():
    manifest = [json.loads(l) for l in (BASE / "blinded_manifest.jsonl").read_text().splitlines() if l.strip()]
    a1 = {r["trace_id"]: r for r in (json.loads(l) for l in (BASE / "a1_labels.jsonl").read_text().splitlines() if l.strip())}
    a2 = {r["trace_id"]: r for r in (json.loads(l) for l in (BASE / "a2_labels.jsonl").read_text().splitlines() if l.strip())}
    adj = {r["trace_id"]: r for r in (json.loads(l) for l in (BASE / "adjudications_gemini.jsonl").read_text().splitlines() if l.strip())}
    prepass = json.loads((BASE / "problem_prepass_s76.json").read_text())
    multi_ids = set(prepass["both_multi_ids"])

    # Check exact §3.3 coarse definition in gsm8k_rubric.md (let's also inspect and verify)
    summary_out = {
        "n_eligible_traces": len(manifest),
        "n_disagreements_adjudicated": len(adj),
        "s76_multi_method_count": len(multi_ids),
        "models": {},
    }

    for model_name, main_dir, tag in [
        ("Qwen/Qwen2.5-1.5B-Instruct", T3B_MAIN, "t3b_qwen"),
        ("unsloth/Llama-3.2-3B-Instruct", T4_MAIN, "t4_llama"),
    ]:
        # Build primary adjudicated labels JSONL for official t3_inference.py CLI
        adj_rows = []
        per_arm_dist_adj = defaultdict(Counter)
        per_arm_dist_a1 = defaultdict(Counter)
        per_arm_dist_a2 = defaultdict(Counter)

        sets_primary = defaultdict(dict)
        sets_a1 = defaultdict(dict)
        sets_a2 = defaultdict(dict)
        sets_strict = defaultdict(dict)
        sets_coarse = defaultdict(dict)
        sets_second_route = defaultdict(dict)

        for it in manifest:
            if it["model"] != model_name:
                continue
            tid = it["trace_id"]
            c1, c2 = a1[tid]["code"], a2[tid]["code"]
            final = c1 if c1 == c2 else adj[tid]["code"]
            adj_rows.append({
                "model": it["model"],
                "seed": it["seed"],
                "arm": it["arm"],
                "problem_id": it["problem_id"],
                "rollout_index": it["rollout_index"],
                "family": final,
            })
            per_arm_dist_adj[it["arm"]][final] += 1
            per_arm_dist_a1[it["arm"]][c1] += 1
            per_arm_dist_a2[it["arm"]][c2] += 1

            k_fit = (it["seed"], it["arm"])
            k_tr = (it["problem_id"], it["rollout_index"])
            sets_primary[k_fit][k_tr] = {final}
            sets_a1[k_fit][k_tr] = {c1}
            sets_a2[k_fit][k_tr] = {c2}
            sets_strict[k_fit][k_tr] = {c1} if c1 == c2 else set()
            sets_coarse[k_fit][k_tr] = {COARSE[final]}
            sr = {final}
            if final == c1 and a1[tid].get("second_route") in FAMILIES:
                sr.add(a1[tid]["second_route"])
            if final == c2 and a2[tid].get("second_route") in FAMILIES:
                sr.add(a2[tid]["second_route"])
            sets_second_route[k_fit][k_tr] = sr

        adj_path = BASE / f"adjudicated_labels_{tag}.jsonl"
        adj_path.write_text("\n".join(json.dumps(r) for r in adj_rows) + "\n")

        # Run official t3_inference.py CLI verbatim!
        official_out = subprocess.check_output(
            [PYTHON, T3_INF, "--main", str(main_dir), "--adjudicated-labels", str(adj_path)],
            text=True,
        )
        official_json = json.loads(official_out)
        (BASE / f"{tag}_coverage8_official.json").write_text(official_out)

        sens = {
            "primary_adjudicated_official": summarize_result(official_json),
            "a1_only": summarize_result(compute_custom_cov(main_dir, sets_a1)),
            "a2_only": summarize_result(compute_custom_cov(main_dir, sets_a2)),
            "strict_agreement": summarize_result(compute_custom_cov(main_dir, sets_strict)),
            "coarse_partition": summarize_result(compute_custom_cov(main_dir, sets_coarse, supported_set={"F1", "F24", "F3", "F5", "F6"})),
            "second_route_inclusive": summarize_result(compute_custom_cov(main_dir, sets_second_route)),
            "s76_multi_method_102": summarize_result(compute_custom_cov(main_dir, sets_primary, problem_subset=multi_ids)),
        }
        summary_out["models"][tag] = {
            "model_name": model_name,
            "official_cli_path": str(BASE / f"{tag}_coverage8_official.json"),
            "adjudicated_labels_path": str(adj_path),
            "per_arm_distribution_adjudicated": {k: dict(v) for k, v in per_arm_dist_adj.items()},
            "per_arm_distribution_a1": {k: dict(v) for k, v in per_arm_dist_a1.items()},
            "per_arm_distribution_a2": {k: dict(v) for k, v in per_arm_dist_a2.items()},
            "analyses": sens,
        }

    (BASE / "coverage_summary.json").write_text(json.dumps(summary_out, indent=2))
    for tag, mdata in summary_out["models"].items():
        print(f"\n=== {tag.upper()} ({mdata['model_name']}) ===")
        for aname, adata in mdata["analyses"].items():
            am = adata["arm_means"]
            ov = adata["paired"]["our_method-minus-vanilla"]["coverage8"]
            ob = adata["paired"]["our_method-minus-best_baseline"]["coverage8"]
            bv = adata["paired"]["best_baseline-minus-vanilla"]["coverage8"]
            print(
                f"  {aname:28s}: van={am['vanilla']*100:5.2f}% our={am['our_method']*100:5.2f}% bb={am['best_baseline']*100:5.2f}% | "
                f"our-van={ov['mean']*100:+5.2f}pp (LB {ov['lower95']*100:+6.2f}) | "
                f"our-bb={ob['mean']*100:+5.2f}pp (LB {ob['lower95']*100:+6.2f}) | bb-van={bv['mean']*100:+5.2f}pp"
            )


if __name__ == "__main__":
    main()
