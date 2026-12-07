#!/usr/bin/env python3
"""Blinded two-annotator GSM8K rubric runner & exact §7.3 agreement statistics."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import random
import re
import sys
import time
import urllib.error
import urllib.request

VALID_CODES = ("F1", "F2", "F3", "F4", "F5", "F6", "UNS", "AMB", "UNC")
FAMILIES = ("F1", "F2", "F3", "F4", "F5", "F6")
COARSE_MAP = {"F1": "F1", "F2": "F24", "F4": "F24", "F3": "F3", "F5": "F5", "F6": "F6",
              "UNS": "UNS", "AMB": "AMB", "UNC": "UNC"}
UNS_RULES = {"4.1", "4.2", "4.3", "4.4", "4.5", "4.6"}


def build_annotator_prompt(rubric_text: str) -> str:
    """Build exact §10 prompt with §3-§6 inlined verbatim from gsm8k_rubric.md."""
    s3_to_s6 = re.search(r"(?ms)^## 3\. Method families.*?(?=^## 7\.)", rubric_text)
    s10 = re.search(r"(?ms)^## 10\. Annotator instructions.*?\n(.*?)\Z", rubric_text)
    if not s3_to_s6 or not s10:
        raise ValueError("Could not extract §3-§6 and §10 from gsm8k_rubric.md")
    instr = "\n".join(
        line[2:] if line.startswith("> ") else ("" if line == ">" else line)
        for line in s10.group(1).strip().splitlines()
    ).strip()
    return (
        instr
        + "\n\n"
        + "=== RUBRIC REFERENCE (§3–§6) ===\n\n"
        + s3_to_s6.group(0).strip()
        + "\n\n"
        + "=== REQUIRED JSON SCHEMA (§7.2) ===\n"
        + '{"trace_id": "<id>", "code": "F1|F2|F3|F4|F5|F6|UNS|AMB|UNC", '
        + '"decisive_span": "<exact verbatim substring of the student solution>", '
        + '"uns_rule": "4.1|4.2|4.3|4.4|4.5|4.6 or null", '
        + '"amb_reason": "<string or null>", "second_route": "F1|F2|F3|F4|F5|F6 or null"}\n'
    )


def call_chat_api(provider: str, model: str, system_prompt: str, user_msg: str, max_tokens: int = 320):
    if provider == "openai":
        url = "https://api.openai.com/v1/chat/completions"
        key = os.environ["OPENAI_API_KEY"]
    elif provider == "deepseek":
        url = "https://api.deepseek.com/chat/completions"
        key = os.environ["DEEPSEEK_API_KEY"]
    else:
        raise ValueError(f"Unsupported provider: {provider}")
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": max_tokens,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_msg},
        ],
    }
    data = json.dumps(payload).encode("utf-8")
    last_err = None
    for attempt in range(12):
        try:
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"},
            )
            with urllib.request.urlopen(req, timeout=60) as resp:
                obj = json.loads(resp.read().decode("utf-8"))
                return obj.get("model", model), obj["choices"][0]["message"]["content"]
        except urllib.error.HTTPError as e:
            last_err = e
            ra = e.headers.get("Retry-After") if e.headers else None
            wait = float(ra) if ra and ra.replace(".", "", 1).isdigit() else min(30.0, 2.0 * (1.5 ** attempt))
            time.sleep(wait + random.uniform(0.1, 0.8))
        except Exception as e:
            last_err = e
            time.sleep(min(20.0, 1.5 * (attempt + 1)))
    raise RuntimeError(f"API failed ({provider}/{model}): {last_err}")


def validate_output(raw_content: str, trace_id: str, trace_text: str):
    try:
        obj = json.loads(raw_content)
    except Exception:
        return None, "invalid_json"
    if not isinstance(obj, dict):
        return None, "not_dict"
    code = obj.get("code")
    if code not in VALID_CODES:
        return None, f"bad_code:{code}"
    span = obj.get("decisive_span")
    if not isinstance(span, str) or not span.strip():
        return None, "empty_span"
    if span not in trace_text:
        return None, "span_not_substring"
    uns_rule = obj.get("uns_rule")
    if code == "UNS" and uns_rule not in UNS_RULES:
        uns_rule = str(uns_rule) if uns_rule is not None else None
    sec = obj.get("second_route")
    if sec not in FAMILIES:
        sec = None
    return {
        "trace_id": trace_id,
        "code": code,
        "decisive_span": span,
        "uns_rule": uns_rule if code == "UNS" else None,
        "amb_reason": obj.get("amb_reason") if code == "AMB" else None,
        "second_route": sec,
    }, None


def annotate_one(provider: str, model: str, system_prompt: str, item: dict):
    user_msg = (
        f"trace_id: {item['trace_id']}\n\n"
        f"Problem:\n{item['question']}\n\n"
        f"Verified correct numeric answer: {item['gold_answer']}\n\n"
        f"Student solution:\n{item['trace_text']}\n"
    )
    resolved_model = model
    err = None
    for retry in range(2):  # §7.2: one re-query on invalid output
        resolved_model, content = call_chat_api(provider, model, system_prompt, user_msg)
        parsed, err = validate_output(content, item["trace_id"], item["trace_text"])
        if parsed is not None:
            parsed["invalid_retries"] = retry
            parsed["invalid_fallback"] = False
            parsed["model_version"] = resolved_model
            return parsed
    return {
        "trace_id": item["trace_id"],
        "code": "UNC",
        "decisive_span": "",
        "uns_rule": None,
        "amb_reason": None,
        "second_route": None,
        "invalid_retries": 1,
        "invalid_fallback": True,
        "invalid_reason": err,
        "model_version": resolved_model,
    }


def cohen_kappa(y1, y2, labels=None):
    n = len(y1)
    if n == 0:
        return None, None, None
    if labels is None:
        labels = sorted(set(y1) | set(y2))
    c1 = Counter(y1)
    c2 = Counter(y2)
    po = sum(1 for a, b in zip(y1, y2) if a == b) / n
    pe = sum((c1[k] / n) * (c2[k] / n) for k in labels)
    kappa = 1.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)
    return kappa, po, pe


def problem_cov_binary(codes):
    fams = {c for c in codes if c in FAMILIES}
    return 1 if len(fams) >= 2 else 0


def compute_stats(items, a1_map, a2_map, bootstrap_n=10000, bootstrap_seed=20261209, all_problem_ids=None):
    y1 = [a1_map[it["trace_id"]]["code"] for it in items]
    y2 = [a2_map[it["trace_id"]]["code"] for it in items]

    # 1. Trace-level 9-class kappa
    k9, po9, pe9 = cohen_kappa(y1, y2, VALID_CODES)

    # 2a. Restricted to both F1-F6
    f_pairs = [(a, b) for a, b in zip(y1, y2) if a in FAMILIES and b in FAMILIES]
    kf, pof, _ = cohen_kappa([a for a, _ in f_pairs], [b for _, b in f_pairs], FAMILIES)

    # 2b. Binary verified (F1-F6) vs not verified (UNS/AMB/UNC)
    v1 = [1 if a in FAMILIES else 0 for a in y1]
    v2 = [1 if b in FAMILIES else 0 for b in y2]
    kv, pov, _ = cohen_kappa(v1, v2, (0, 1))
    pabak_v = 2 * pov - 1 if pov is not None else None

    # 3. Coarse partition
    c1 = [COARSE_MAP[a] for a in y1]
    c2 = [COARSE_MAP[b] for b in y2]
    kc, poc, _ = cohen_kappa(c1, c2, sorted(set(COARSE_MAP.values())))

    # 4. Problem-level cov_p per (model, seed, arm) checkpoint over the FULL problem denominator
    # (including checkpoint-problem pairs with zero verified successes, where both raters assign cov=0).
    all_ckpts = sorted({(it["model"], it["seed"], it["arm"]) for it in items})
    all_pids_set = set(it["problem_id"] for it in items)
    if all_problem_ids:
        all_pids_set |= set(all_problem_ids)
    all_pids = sorted(all_pids_set)
    by_ckpt_prob = {(m, s, a, pid): ([], []) for (m, s, a) in all_ckpts for pid in all_pids}
    for it, a, b in zip(items, y1, y2):
        key = (it["model"], it["seed"], it["arm"], it["problem_id"])
        by_ckpt_prob[key][0].append(a)
        by_ckpt_prob[key][1].append(b)
    p1_cov = [problem_cov_binary(v[0]) for v in by_ckpt_prob.values()]
    p2_cov = [problem_cov_binary(v[1]) for v in by_ckpt_prob.values()]
    kp, pop, _ = cohen_kappa(p1_cov, p2_cov, (0, 1))
    pabak_p = 2 * pop - 1 if pop is not None else None
    cov_both_pos = sum(1 for a, b in zip(p1_cov, p2_cov) if a == 1 and b == 1)
    cov_disagree = sum(1 for a, b in zip(p1_cov, p2_cov) if a != b)

    # Problem-cluster bootstrap (10,000 resamples of unique problem_ids)
    # Mathematically identical to trace-level resampling, using per-problem contingency tables.
    by_prob = defaultdict(list)
    for idx, it in enumerate(items):
        by_prob[it["problem_id"]].append(idx)
    probs = all_pids
    n_p = len(probs)
    code_idx = {c: i for i, c in enumerate(VALID_CODES)}
    coarse_labels = sorted(set(COARSE_MAP.values()))
    coarse_idx = {c: i for i, c in enumerate(coarse_labels)}
    fam_idx = {c: i for i, c in enumerate(FAMILIES)}
    K9, KF, KC = len(VALID_CODES), len(FAMILIES), len(coarse_labels)

    # Precompute per-problem confusion matrices (exact)
    p_cm9 = []
    p_cmf = []
    p_cmv = []
    p_cmc = []
    p_cmp = []
    for pid in probs:
        idxs = by_prob.get(pid, [])
        m9 = [0] * (K9 * K9)
        mf = [0] * (KF * KF)
        mv = [0] * 4
        mc = [0] * (KC * KC)
        sub_ck = {ck: ([], []) for ck in all_ckpts}
        for i in idxs:
            a, b = y1[i], y2[i]
            m9[code_idx[a] * K9 + code_idx[b]] += 1
            va = 1 if a in FAMILIES else 0
            vb = 1 if b in FAMILIES else 0
            mv[va * 2 + vb] += 1
            if va and vb:
                mf[fam_idx[a] * KF + fam_idx[b]] += 1
            mc[coarse_idx[COARSE_MAP[a]] * KC + coarse_idx[COARSE_MAP[b]]] += 1
            it = items[i]
            sub_ck[(it["model"], it["seed"], it["arm"])][0].append(a)
            sub_ck[(it["model"], it["seed"], it["arm"])][1].append(b)
        mp = [0] * 4
        for v in sub_ck.values():
            mp[problem_cov_binary(v[0]) * 2 + problem_cov_binary(v[1])] += 1
        p_cm9.append(m9)
        p_cmf.append(mf)
        p_cmv.append(mv)
        p_cmc.append(mc)
        p_cmp.append(mp)

    def kappa_from_cm(cm_flat, k):
        n = sum(cm_flat)
        if n == 0:
            return None
        po = sum(cm_flat[i * k + i] for i in range(k)) / n
        pe = 0.0
        for i in range(k):
            r_sum = sum(cm_flat[i * k + j] for j in range(k))
            c_sum = sum(cm_flat[j * k + i] for j in range(k))
            pe += (r_sum * c_sum) / (n * n)
        return 1.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)

    rng = random.Random(bootstrap_seed)
    boot_k9, boot_kf, boot_kv, boot_kc, boot_kp = [], [], [], [], []
    for _ in range(bootstrap_n):
        counts = Counter(rng.randrange(n_p) for _ in range(n_p))
        s9 = [0] * (K9 * K9)
        sf = [0] * (KF * KF)
        sv = [0] * 4
        sc = [0] * (KC * KC)
        sp = [0] * 4
        for pi, w in counts.items():
            m9 = p_cm9[pi]
            for j, val in enumerate(m9):
                if val:
                    s9[j] += w * val
            mf = p_cmf[pi]
            for j, val in enumerate(mf):
                if val:
                    sf[j] += w * val
            mv = p_cmv[pi]
            for j in range(4):
                sv[j] += w * mv[j]
            mc = p_cmc[pi]
            for j, val in enumerate(mc):
                if val:
                    sc[j] += w * val
            mp = p_cmp[pi]
            for j in range(4):
                sp[j] += w * mp[j]
        boot_k9.append(kappa_from_cm(s9, K9))
        bkf = kappa_from_cm(sf, KF)
        if bkf is not None:
            boot_kf.append(bkf)
        boot_kv.append(kappa_from_cm(sv, 2))
        boot_kc.append(kappa_from_cm(sc, KC))
        boot_kp.append(kappa_from_cm(sp, 2))

    def ci95(arr):
        if not arr:
            return [None, None]
        s = sorted(arr)
        return [s[int(0.025 * len(s))], s[int(0.975 * len(s))]]

    # Unclassifiable fraction per model/arm/annotator & confusion matrix
    cm = {r: {c: 0 for c in VALID_CODES} for r in VALID_CODES}
    for a, b in zip(y1, y2):
        cm[a][b] += 1

    strata = defaultdict(list)
    for idx, it in enumerate(items):
        strata[(it["model"], it["arm"])].append(idx)
    by_stratum = {}
    for (m, arm), idxs in sorted(strata.items()):
        sy1 = [y1[i] for i in idxs]
        sy2 = [y2[i] for i in idxs]
        sk, spo, _ = cohen_kappa(sy1, sy2, VALID_CODES)
        by_stratum[f"{m}|{arm}"] = {
            "n": len(idxs),
            "kappa_9": sk,
            "po_9": spo,
            "a1_unclassifiable_frac": sum(1 for a in sy1 if a not in FAMILIES) / len(idxs),
            "a2_unclassifiable_frac": sum(1 for b in sy2 if b not in FAMILIES) / len(idxs),
            "a1_invalid_fallback": sum(1 for i in idxs if a1_map[items[i]["trace_id"]]["invalid_fallback"]),
            "a2_invalid_fallback": sum(1 for i in idxs if a2_map[items[i]["trace_id"]]["invalid_fallback"]),
        }

    return {
        "n_eligible_traces": len(items),
        "n_problems": len(probs),
        "bootstrap_resamples": bootstrap_n,
        "bootstrap_seed": bootstrap_seed,
        "item1_trace_9class": {"kappa": k9, "ci95": ci95(boot_k9), "po": po9, "pe": pe9},
        "item2a_both_family": {"kappa": kf, "ci95": ci95(boot_kf), "po": pof, "n": len(f_pairs)},
        "item2b_verified_binary": {"kappa": kv, "ci95": ci95(boot_kv), "po": pov, "pabak": pabak_v},
        "item3_coarse_partition": {"kappa": kc, "ci95": ci95(boot_kc), "po": poc},
        "item4_problem_cov8": {"kappa": kp, "ci95": ci95(boot_kp), "po": pop, "pabak": pabak_p, "n_pairs": len(p1_cov), "both_pos": cov_both_pos, "disagree": cov_disagree},
        "a1_marginals": dict(Counter(y1)),
        "a2_marginals": dict(Counter(y2)),
        "confusion_matrix_a1_rows_a2_cols": cm,
        "by_stratum": by_stratum,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rubric", required=True)
    ap.add_argument("--prompt-file", default=None)
    ap.add_argument("--expected-prompt-sha256", default=None)
    ap.add_argument("--inputs", nargs="+", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--a1-provider", default="openai")
    ap.add_argument("--a1-model", default="gpt-4.1-mini")
    ap.add_argument("--a2-provider", default="deepseek")
    ap.add_argument("--a2-model", default="deepseek-chat")
    ap.add_argument("--shuffle-seed", type=int, default=20261208)
    ap.add_argument("--bootstrap-seed", type=int, default=20261209)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--all-problems-json", default=None, help="JSON file (e.g. problem_prepass_s76.json) containing all problem IDs for full Item-4 denominator")
    ap.add_argument("--only", choices=("all", "prep", "a1", "a2", "stats"), default="all")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if args.prompt_file:
        prompt_text = Path(args.prompt_file).read_text(encoding="utf-8")
    else:
        rubric_text = Path(args.rubric).read_text(encoding="utf-8")
        prompt_text = build_annotator_prompt(rubric_text)
    actual_sha = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
    if args.expected_prompt_sha256 and actual_sha != args.expected_prompt_sha256:
        raise ValueError(f"Prompt SHA mismatch: {actual_sha} != {args.expected_prompt_sha256}")
    (out_dir / "annotator_prompt_used.txt").write_text(prompt_text, encoding="utf-8")

    manifest_path = out_dir / "blinded_manifest.jsonl"
    if args.only in ("a1", "a2", "stats") and manifest_path.exists():
        items = [json.loads(l) for l in manifest_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    else:
        items = []
        for p in args.inputs:
            for line in Path(p).read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                if r.get("verified_reward") != 1:
                    continue
                key_str = f"{r['model']}|{r['seed']}|{r['arm']}|{r['problem_id']}|{r['rollout_index']}"
                tid = hashlib.sha256(f"{args.shuffle_seed}:{key_str}".encode()).hexdigest()[:12]
                items.append({
                    "trace_id": tid,
                    "model": r["model"],
                    "seed": r["seed"],
                    "arm": r["arm"],
                    "problem_id": r["problem_id"],
                    "rollout_index": r["rollout_index"],
                    "question": r["question"],
                    "gold_answer": r["gold_answer"],
                    "trace_text": r["raw_text"],
                })
        assert len({it["trace_id"] for it in items}) == len(items), "trace_id collision"
        rng = random.Random(args.shuffle_seed)
        rng.shuffle(items)
        manifest_path.write_text(
            "\n".join(json.dumps(it, ensure_ascii=False) for it in items) + "\n", encoding="utf-8"
        )
    print(f"Prepared {len(items)} blinded eligible traces (prompt sha256={actual_sha[:12]}).", flush=True)
    if args.only == "prep":
        return

    def run_annotator(tag, provider, model):
        res_path = out_dir / f"{tag}_labels.jsonl"
        part_path = out_dir / f"{tag}_labels.part.jsonl"
        existing = {}
        for src in (res_path, part_path):
            if src.exists():
                for ln in src.read_text(encoding="utf-8").splitlines():
                    if ln.strip():
                        o = json.loads(ln)
                        existing[o["trace_id"]] = o
        todo = [it for it in items if it["trace_id"] not in existing]
        print(f"[{tag}] {provider}/{model}: {len(existing)} cached, {len(todo)} to annotate...", flush=True)
        if todo:
            with part_path.open("a", encoding="utf-8") as pf, ThreadPoolExecutor(max_workers=args.workers) as ex:
                done = 0
                batch_sz = max(args.workers * 4, 64)
                for start in range(0, len(todo), batch_sz):
                    chunk = todo[start : start + batch_sz]
                    futs = {ex.submit(annotate_one, provider, model, prompt_text, it): it for it in chunk}
                    for fut in as_completed(futs):
                        o = fut.result()
                        existing[o["trace_id"]] = o
                        pf.write(json.dumps(o, ensure_ascii=False) + "\n")
                        done += 1
                        if done % 200 == 0 or done == len(todo):
                            pf.flush()
                            print(f"[{tag}] {done}/{len(todo)} done ({len(existing)}/{len(items)} total)", flush=True)
        ordered = [existing[it["trace_id"]] for it in items]
        res_path.write_text("\n".join(json.dumps(o, ensure_ascii=False) for o in ordered) + "\n", encoding="utf-8")
        return existing

    if args.only == "a1":
        run_annotator("a1", args.a1_provider, args.a1_model)
        return
    if args.only == "a2":
        run_annotator("a2", args.a2_provider, args.a2_model)
        return
    if args.only == "stats":
        a1_map = {o["trace_id"]: o for o in (json.loads(l) for l in (out_dir / "a1_labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
        a2_map = {o["trace_id"]: o for o in (json.loads(l) for l in (out_dir / "a2_labels.jsonl").read_text(encoding="utf-8").splitlines() if l.strip())}
    else:
        a1_map = run_annotator("a1", args.a1_provider, args.a1_model)
        a2_map = run_annotator("a2", args.a2_provider, args.a2_model)

    all_pids = None
    if args.all_problems_json:
        pj = json.loads(Path(args.all_problems_json).read_text(encoding="utf-8"))
        if isinstance(pj, dict) and "a1" in pj:
            all_pids = sorted(pj["a1"].keys())
        elif isinstance(pj, list):
            all_pids = sorted(pj)
    stats = compute_stats(items, a1_map, a2_map, bootstrap_n=10000, bootstrap_seed=args.bootstrap_seed, all_problem_ids=all_pids)
    stats["a1_versions"] = sorted({v["model_version"] for v in a1_map.values()})
    stats["a2_versions"] = sorted({v["model_version"] for v in a2_map.values()})
    stats["prompt_sha256"] = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()
    (out_dir / "agreement_stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    # Export disagreements for inspection/adjudication
    disag = []
    for it in items:
        l1, l2 = a1_map[it["trace_id"]], a2_map[it["trace_id"]]
        if l1["code"] != l2["code"]:
            disag.append({
                "trace_id": it["trace_id"],
                "problem_id": it["problem_id"],
                "question": it["question"],
                "gold_answer": it["gold_answer"],
                "trace_text": it["trace_text"],
                "a1": l1,
                "a2": l2,
            })
    (out_dir / "disagreements.jsonl").write_text(
        "\n".join(json.dumps(d, ensure_ascii=False) for d in disag) + "\n", encoding="utf-8"
    )
    print(json.dumps({
        "n_traces": stats["n_eligible_traces"],
        "item1_k9": stats["item1_trace_9class"],
        "item2a_kf": stats["item2a_both_family"],
        "item2b_kv": stats["item2b_verified_binary"],
        "item3_kc": stats["item3_coarse_partition"],
        "item4_kp": stats["item4_problem_cov8"],
        "n_disagreements": len(disag),
        "by_stratum": stats["by_stratum"],
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
