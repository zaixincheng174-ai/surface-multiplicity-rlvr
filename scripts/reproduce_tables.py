#!/usr/bin/env python3
"""Reproduce Main Tables 1-4 and export JMLR Online Appendices 1-3 (Markdown + CSV)."""

from __future__ import annotations

import csv
import json
import math
import statistics
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
RES = REPO_ROOT / "results"
OA_DIR = REPO_ROOT / "online_appendix"
CSV_DIR = OA_DIR / "csv"
CSV_DIR.mkdir(parents=True, exist_ok=True)

T_CRIT_2DF = 2.919985580355516  # one-sided 95% t-quantile with df = 2


def fisher_ci(r: float, n: int = 6) -> tuple[float, float]:
    z = math.atanh(r)
    se = 1.0 / math.sqrt(n - 3)
    return math.tanh(z - 1.95996398454 * se), math.tanh(z + 1.95996398454 * se)


def paired_t_lb(diffs: list[float]) -> tuple[float, float]:
    mean_d = statistics.mean(diffs)
    sd = statistics.stdev(diffs)
    return mean_d, mean_d - T_CRIT_2DF * sd / math.sqrt(len(diffs))


def write_csv(name: str, headers: list[str], rows: list[list[object]]) -> None:
    with (CSV_DIR / name).open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(headers)
        w.writerows(rows)


def reproduce_table1_and_oa1() -> None:
    t1_main = json.loads((RES / "t1/results_main.json").read_text())
    t1_rep = json.loads((RES / "t1/results_t1_rep.json").read_text())
    t1_pf = json.loads((RES / "t1/pretrain_forecasts.json").read_text())
    t1_head = json.loads((RES / "t1/head_results.json").read_text())

    print("=== TABLE 1(C): Independent BF16 Replication (f1-f6, seeds 201-203) ===")
    rows_c = [
        ("FP32 SGD tangent", "fp32_own", "fp32_cross", "fp32_own", "fp32_cross"),
        ("FP32 AdamW forecast", "fp32_cross", "fp32_own", "fp32_cross", "fp32_own"),
        ("BF16 one-step forecast", "bf16_own", "bf16_own", "bf16_own", "bf16_own"),
        ("Token prior, raw gap", "prior_raw", "prior_raw", None, None),
        ("Token prior, calibrated", "prior_cal_derived", "prior_raw", "prior", "prior"),
        ("Probe-norm sum", "probe_norm_ctrl", "probe_norm_ctrl", None, None),
        ("Tabular self-flow", None, None, "ode", "ode"),
        ("Zero", None, None, "zero", "zero"),
    ]
    for label, ks, ka, ms, ma in rows_c:
        if ks == "prior_cal_derived":
            rs = -t1_rep["scores"]["lora_sgd"]["seed_mean_step48_ordering"]["prior_raw"]["pearson"]
            ps = -t1_rep["scores"]["lora_sgd"]["seed_mean_step48_ordering"]["prior_raw"]["spearman"]
        else:
            rs = t1_rep["scores"]["lora_sgd"]["seed_mean_step48_ordering"][ks]["pearson"] if ks else None
            ps = t1_rep["scores"]["lora_sgd"]["seed_mean_step48_ordering"][ks]["spearman"] if ks else None
        ra = t1_rep["scores"]["lora_adamw"]["seed_mean_step48_ordering"][ka]["pearson"] if ka else None
        pa = t1_rep["scores"]["lora_adamw"]["seed_mean_step48_ordering"][ka]["spearman"] if ka else None
        es = t1_rep["scores"]["lora_sgd"]["pooled_step1_mae"][ms] if ms else None
        ea = t1_rep["scores"]["lora_adamw"]["pooled_step1_mae"][ma] if ma else None
        fmt = lambda v, d=3: f"{v:+.{d}f}" if v is not None else "   --"
        fmtm = lambda v: f"{v:.5f}" if v is not None else "     --"
        print(f"  {label:24s} | SGD r={fmt(rs)} rho={fmt(ps)} | AdamW r={fmt(ra)} rho={fmt(pa)} | MAE SGD={fmtm(es)} AdamW={fmtm(ea)}")

    r_sgd = t1_rep["scores"]["lora_sgd"]["seed_mean_step48_ordering"]["fp32_own"]["pearson"]
    r_ad_sgd = t1_rep["scores"]["lora_adamw"]["seed_mean_step48_ordering"]["fp32_cross"]["pearson"]
    r_ad_own = t1_rep["scores"]["lora_adamw"]["seed_mean_step48_ordering"]["fp32_own"]["pearson"]
    print(f"  Fisher-z 95% CIs (n=6): SGD {r_sgd:.3f} {tuple(round(x,3) for x in fisher_ci(r_sgd))}; "
          f"AdamW-by-SGD {r_ad_sgd:.3f} {tuple(round(x,3) for x in fisher_ci(r_ad_sgd))}; "
          f"AdamW-by-AdamW {r_ad_own:.3f} {tuple(round(x,3) for x in fisher_ci(r_ad_own))}")

    # Export Online Appendix 1 (per-seed replication, BF16 one-step forecasts, frozen-head replay)
    parts = ["f1", "f2", "f3", "f4", "f5", "f6"]
    rep_rows = []
    bf16_rows = []
    for p in parts:
        tags = t1_rep["fresh_partitions"][p]
        tag_str = f"({tags[0]},{tags[1]})" if isinstance(tags, list) else str(tags)
        s_vals = [t1_rep["scores"]["lora_sgd"]["by_seed"][str(s)]["obs_step48"][p] for s in [201, 202, 203]]
        a_vals = [t1_rep["scores"]["lora_adamw"]["by_seed"][str(s)]["obs_step48"][p] for s in [201, 202, 203]]
        fs = t1_rep["pretrain"]["fp32_forecasts"]["lora_sgd"][p]["D"]
        fa = t1_rep["pretrain"]["fp32_forecasts"]["lora_adamw"][p]["D"]
        rep_rows.append([p, tag_str, *[round(v, 3) for v in s_vals], round(statistics.mean(s_vals), 3), round(fs, 4),
                         *[round(v, 3) for v in a_vals], round(statistics.mean(a_vals), 3), round(fa, 4)])
        bs = t1_pf["bf16_forecasts"]["lora_sgd"][p]
        ba = t1_pf["bf16_forecasts"]["lora_adamw"][p]
        bf16_rows.append([p, tag_str, round(bs["D"], 4), round(bs["paired_mc_se"], 4),
                          round(ba["D"], 4), round(ba["paired_mc_se"], 4)])

    write_csv("oa1_replication_per_seed.csv",
              ["assignment", "tags", "sgd_201", "sgd_202", "sgd_203", "sgd_mean", "sgd_fp32_forecast",
               "adamw_201", "adamw_202", "adamw_203", "adamw_mean", "adamw_fp32_forecast"], rep_rows)
    write_csv("oa1_bf16_onestep_forecasts.csv",
              ["assignment", "tags", "sgd_bf16_forecast", "sgd_mc_se", "adamw_bf16_forecast", "adamw_mc_se"], bf16_rows)

    md = ["# Online Appendix 1: Single-Decision Assay & Independent Replication Data\n",
          "Generated directly from `results/t1/` via `scripts/reproduce_tables.py`.\n",
          "## Table OA1.1: Independent BF16 Replication Step-48 Contrasts by Seed\n",
          "| Assign. | Tags | SGD 201 | SGD 202 | SGD 203 | SGD Mean | SGD FP32 | AdamW 201 | AdamW 202 | AdamW 203 | AdamW Mean | AdamW FP32 |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rep_rows:
        md.append("| " + " | ".join(str(x) for x in r) + " |")
    md += ["\n## Table OA1.2: Pre-Training BF16 Disposable-Copy One-Step Forecasts (`mc_count=32`)\n",
           "| Assign. | Tags | SGD Forecast | SGD s.e. | AdamW Forecast | AdamW s.e. |",
           "|---|---|---:|---:|---:|---:|"]
    for r in bf16_rows:
        md.append("| " + " | ".join(str(x) for x in r) + " |")
    md += ["\n*Full original per-partition and 12-cell frozen-head replay records are in `results/t1/results_main.json` and `results/t1/head_results.json`.*\n"]
    (OA_DIR / "online_appendix_1_t1_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def reproduce_tables2_3_and_oa2() -> None:
    t2 = json.loads((RES / "t2/main_5seed_results.json").read_text())
    t2_dev = json.loads((RES / "t2/dev_screen.json").read_text())
    t2_2a2b = json.loads((RES / "t2/immediate_2a2b_summary.json").read_text())
    aud = json.loads((RES / "audits/stage3_local_audits.json").read_text())

    print("\n=== TABLE 2: Controlled Immediate-Depth Countdown (5 rotated seeds) ===")
    w2i = aud["weakness2_warm_conditional_values"]["immediate"]
    w5i = aud["weakness5_verifier_sensitivity_and_both_mirrors"]["bounded_contrasts_and_both_mirrors"]["immediate"]
    for s in [101, 102, 103, 104, 105]:
        cv = t2["comparisons"][f"{s}/immediate/vanilla"]
        cs = t2["comparisons"][f"{s}/immediate/selected"]
        fms = cv["forced_marker_swap_components"]
        res_v = cv["final"] - (fms["selection"] + fms["execution"])
        g4 = w2i[str(s)]["4A-1B"]["singleton_minus_multi_any"] * 100
        g1 = w2i[str(s)]["1A-4B"]["singleton_minus_multi_any"] * 100
        dlt = w5i[str(s)]["selected_minus_vanilla"]
        print(f"  Seed {s} ({'PQ' if cv['parity'] else 'SC'}): van D36={cv['final']:+.3f} (sel={fms['selection']:+.3f}, exec={fms['execution']:+.3f}, res={res_v:+.3f}) "
              f"| invpi D36={cs['final']:+.3f} | warm_any 4A1B={g4:+.2f}pp 1A4B={g1:+.2f}pp | d_dual8 4A1B={dlt['4A1B_ddual8_pp']:+.2f} 1A4B={dlt['1A4B_ddual8_pp']:+.2f}")

    print("\n=== TABLE 3: Exact Projected Variance Ratios (64 dev prompts, tau=0.03) ===")
    w4i = aud["weakness4_snis_scale_audit"]["immediate"]
    w4d = aud["weakness4_snis_scale_audit"]["delayed"]
    for key in ["invpi_mean", "raw_branch_loo", "invpi_snis_matched_7_over_8", "invpi_snis_trained_unscaled"]:
        print(f"  {key:30s}: imm={w4i[key]['ratio_vs_vanilla']:.2f}x | del={w4d[key]['ratio_vs_vanilla']:.2f}x")

    # Export Online Appendix 2 (delayed-depth 3-panel table + 2A-2B controls)
    w2d = aud["weakness2_warm_conditional_values"]["delayed"]
    w5d = aud["weakness5_verifier_sensitivity_and_both_mirrors"]["bounded_contrasts_and_both_mirrors"]["delayed"]
    del_rows = []
    for s in [101, 102, 103, 104, 105]:
        cv = t2["comparisons"][f"{s}/delayed/vanilla"]
        cs = t2["comparisons"][f"{s}/delayed/selected"]
        fv = cv["forced_marker_swap_components"]
        fs = cs["forced_marker_swap_components"]
        rv = (cv["final"] - fv["selection"] - fv["execution"]) if cv["final"] is not None else None
        rs = (cs["final"] - fs["selection"] - fs["execution"]) if cs["final"] is not None else None
        d5 = w5d[str(s)]
        g4 = w2d[str(s)]["4A-1B"]
        g1 = w2d[str(s)]["1A-4B"]
        del_rows.append([
            s, "PQ" if cv["parity"] else "SC",
            round(cv["final"], 3) if cv["final"] is not None else "--", round(fv["selection"], 3), round(fv["execution"], 3),
            round(rv, 3) if rv is not None else "--",
            round(cs["final"], 3) if cs["final"] is not None else "--", round(fs["selection"], 3), round(fs["execution"], 3),
            round(rs, 3) if rs is not None else "--",
            round(d5["vanilla"]["bounded_D_prob"], 3), round(d5["selected"]["bounded_D_prob"], 3),
            round(d5["selected_minus_vanilla"]["4A1B_dp1_pp"], 2), round(d5["selected_minus_vanilla"]["1A4B_dp1_pp"], 2),
            round(d5["selected_minus_vanilla"]["4A1B_ddual8_pp"], 2), round(d5["selected_minus_vanilla"]["1A4B_ddual8_pp"], 2),
            round(g4["singleton_minus_multi_any"] * 100, 2), f"[{g4['ci95_any'][0]*100:+.2f}, {g4['ci95_any'][1]*100:+.2f}]",
            round(g1["singleton_minus_multi_any"] * 100, 2), f"[{g1['ci95_any'][0]*100:+.2f}, {g1['ci95_any'][1]*100:+.2f}]",
        ])
    write_csv("oa2_delayed_countdown.csv",
              ["seed", "parity", "van_D36", "van_sel", "van_exec", "van_res", "invpi_D36", "invpi_sel", "invpi_exec", "invpi_res",
               "D_prob_van", "D_prob_invpi", "dp1_4A1B", "dp1_1A4B", "ddual8_4A1B", "ddual8_1A4B",
               "warm_gap_4A1B", "warm_ci_4A1B", "warm_gap_1A4B", "warm_ci_1A4B"], del_rows)

    rows_2a2b = [[int(s), v["delta_L36"], v["pass1_pct"], v["pass8_pct"], v["dual8_pct"]] for s, v in sorted(t2_2a2b.items())]
    write_csv("oa2_immediate_2a2b_controls.csv", ["seed", "delta_L36", "pass1_pct", "pass8_pct", "dual8_pct"], rows_2a2b)

    md = ["# Online Appendix 2: Controlled Countdown Data Tables\n",
          "Generated directly from `results/t2/` and `results/audits/stage3_local_audits.json` via `scripts/reproduce_tables.py`.\n",
          "## Table OA2.1: Delayed-Depth Countdown Decomposition, Bounded Contrasts & Step-0 Warm Gaps\n",
          "| Seed | Parity | Van D36 | Van Sel | Van Exec | Van Res | InvPi D36 | InvPi Sel | InvPi Exec | InvPi Res | D_prob V | D_prob M | dp1 4A-1B | dp1 1A-4B | ddual8 4A-1B | ddual8 1A-4B | Warm 4A-1B | CI 4A-1B | Warm 1A-4B | CI 1A-4B |",
          "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---|"]
    for r in del_rows:
        md.append("| " + " | ".join(str(x) for x in r) + " |")
    md += ["\n## Table OA2.2: Immediate 2A-2B Balanced-Multiplicity Controls (Step 36, Vanilla)\n",
           "| Seed | Delta L_36 | pass@1 (%) | pass@8 (%) | dual@8 (%) |",
           "|---|---:|---:|---:|---:|"]
    for r in rows_2a2b:
        md.append("| " + " | ".join(str(x) for x in r) + " |")
    md += [f"\n*Development screen ({len(t2_dev)} configurations) is stored in `results/t2/dev_screen.json`.*\n"]
    (OA_DIR / "online_appendix_2_countdown_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def reproduce_table4_and_oa3() -> None:
    t3a = json.loads((RES / "t3_t4/t3a_screen.json").read_text())
    t3b = json.loads((RES / "t3_t4/t3b_results.json").read_text())
    t4 = json.loads((RES / "t3_t4/t4_results.json").read_text())
    tf = json.loads((RES / "t3_t4/train_firing_and_kl_summary.json").read_text())
    aud = json.loads((RES / "audits/stage3_local_audits.json").read_text())
    cov = json.loads((RES / "annotation/coverage_summary.json").read_text())
    agr = json.loads((RES / "annotation/agreement_stats.json").read_text())

    print("\n=== TABLE 4: Natural GSM8K-150 & Zero-Shot OOD SVAMP-150 ===")
    for name, res in [("Qwen", t3b), ("Llama", t4)]:
        for task in ["gsm8k_150", "svamp_150"]:
            p1_v = [f["eval"][task]["pass1"] * 100 for f in res["fits"] if f["arm"] == "vanilla"]
            p1_m = [f["eval"][task]["pass1"] * 100 for f in res["fits"] if f["arm"] == "our_method"]
            p1_g = [f["eval"][task]["pass1"] * 100 for f in res["fits"] if f["arm"] == "best_baseline"]
            p8_v = [f["eval"][task]["pass8"] * 100 for f in res["fits"] if f["arm"] == "vanilla"]
            p8_m = [f["eval"][task]["pass8"] * 100 for f in res["fits"] if f["arm"] == "our_method"]
            p8_g = [f["eval"][task]["pass8"] * 100 for f in res["fits"] if f["arm"] == "best_baseline"]
            mg1_mean, mg1_lb = paired_t_lb([m - g for m, g in zip(p1_m, p1_g)])
            mv1_mean, mv1_lb = paired_t_lb([m - v for m, v in zip(p1_m, p1_v)])
            mg8_mean, mg8_lb = paired_t_lb([m - g for m, g in zip(p8_m, p8_g)])
            mv8_mean, mv8_lb = paired_t_lb([m - v for m, v in zip(p8_m, p8_v)])
            print(f"  {name:5s} {task:9s} | pass@1 V={statistics.mean(p1_v):.2f} M={statistics.mean(p1_m):.2f} G={statistics.mean(p1_g):.2f} "
                  f"| M-G={mg1_mean:+.2f} (LB {mg1_lb:+.2f}) M-V={mv1_mean:+.2f} (LB {mv1_lb:+.2f}) "
                  f"| pass@8 M-G={mg8_mean:+.2f} (LB {mg8_lb:+.2f}) M-V={mv8_mean:+.2f} (LB {mv8_lb:+.2f})")

    it1 = agr["item1_trace_9class"]
    print(f"  Blinded 9-class kappa={it1['kappa']:.4f} CI={[round(x,4) for x in it1['ci95']]} (po={it1['po']:.4f})")

    # Export Online Appendix 3 (18-config screen, all-arm diagnostics, training-batch firing)
    scr_rows = []
    for idx, r in enumerate(t3a):
        c, dv = r["config"], r["dev"]
        scr_rows.append([idx, c["method"], json.dumps(c), r["updates"], round(dv["pass1"]*100, 2),
                         round(dv["pass8"]*100, 2), round(dv["firing_rate"]*100, 2), round(dv["kl_to_base"], 4)])
    write_csv("oa3_t3a_18config_screen.csv",
              ["id", "method", "config_json", "updates", "pass1_pct", "pass8_pct", "firing_pct", "kl_to_base"], scr_rows)

    npd = aud["weakness6_parseability_and_delayed_transfer"]["natural_parseability_decomposition"]
    diag_rows = []
    for mkey, fam, res in [("qwen_t3b", "Qwen", t3b), ("llama_t4", "Llama", t4)]:
        for task, tlbl in [("gsm8k_150", "GSM8K"), ("svamp_150", "SVAMP")]:
            for arm, albl in [("shared_base", "Base"), ("vanilla", "vanilla"), ("our_method", "invpi_mean"), ("best_baseline", "grpo_std")]:
                d = npd[mkey][task][arm]
                if arm == "shared_base":
                    fr = statistics.mean(res["base"][s][task]["firing_rate"] * 100 for s in res["base"])
                else:
                    fr = statistics.mean(f["eval"][task]["firing_rate"] * 100 for f in res["fits"] if f["arm"] == arm)
                diag_rows.append([fam, tlbl, albl, round(d["parseable_pct"], 2), round(d["cap256_pct"], 2),
                                  round(d["cond_correct_given_parseable_pct"], 2), round(fr, 2), round(d["pass1_pct"], 2)])
    write_csv("oa3_natural_all_arm_diagnostics.csv",
              ["model", "task", "arm", "parseable_pct", "cap256_pct", "cond_acc_pct", "firing_pct", "pass1_pct"], diag_rows)

    fire_rows = []
    for fam in ["qwen", "llama"]:
        for seed in ["201", "202", "203"]:
            x = tf[fam][seed]["our_method"]
            fire_rows.append([fam.capitalize(), int(seed), x["n_updates"], x["step1_firing_pct"],
                              x["mean_firing_pct"], x["last10_mean_firing_pct"], x["final_firing_pct"]])
    write_csv("oa3_training_batch_firing.csv",
              ["model", "seed", "updates", "step1_pct", "all_mean_pct", "last10_mean_pct", "final_pct"], fire_rows)

    md = ["# Online Appendix 3: Natural RLVR Screen, All-Arm Diagnostics & Annotation Data\n",
          "Generated directly from `results/t3_t4/`, `results/audits/`, and `results/annotation/` via `scripts/reproduce_tables.py`.\n",
          "## Table OA3.1: Qwen 18-Configuration Development Screen (`t3a_screen.json`)\n",
          "| # | Method | Config | Updates | pass@1 (%) | pass@8 (%) | Firing (%) | Training KL |",
          "|---:|---|---|---:|---:|---:|---:|---:|"]
    for r in scr_rows:
        md.append("| " + " | ".join(str(x) for x in r) + " |")
    md += ["\n## Table OA3.2: Held-Out Diagnostics Across All Arms (3,600 responses/cell)\n",
           "| Model | Task | Arm | Parseable (%) | 256-cap (%) | Cond. Acc. (%) | Firing (%) | pass@1 (%) |",
           "|---|---|---|---:|---:|---:|---:|---:|"]
    for r in diag_rows:
        md.append("| " + " | ".join(str(x) for x in r) + " |")
    md += ["\n## Table OA3.3: Training-Batch Firing Trajectories (`invpi_mean`)\n",
           "| Model | Seed | Updates | Step 1 (%) | All-Update Mean (%) | Last-10 Mean (%) | Final Update (%) |",
           "|---|---:|---:|---:|---:|---:|---:|"]
    for r in fire_rows:
        md.append("| " + " | ".join(str(x) for x in r) + " |")
    md += ["\n*Full coverage@8 sensitivity analyses and frozen rubric artifacts are stored in `results/annotation/coverage_summary.json`, `results/annotation/agreement_stats.json`, `configs/gsm8k_rubric.md`, and `configs/rubric_freeze.json`.*\n"]
    (OA_DIR / "online_appendix_3_natural_and_rubric_tables.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    reproduce_table1_and_oa1()
    reproduce_tables2_3_and_oa2()
    reproduce_table4_and_oa3()
    print(f"\nExported Online Appendices 1-3 to {OA_DIR.relative_to(REPO_ROOT)}/")


if __name__ == "__main__":
    main()
