#!/usr/bin/env python3
"""Blinded §7.5 adjudication of GSM8K annotator disagreements using an independent third model family (Gemini)."""

import argparse
import concurrent.futures
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path


def build_adjudicator_system_prompt(rubric_text: str) -> str:
    return (
        "You are a blinded adjudicator applying §7.5 of the frozen GSM8K Solution-Method Rubric below.\n"
        "Two independent blinded annotators (Annotator X and Annotator Y) disagreed on one student solution.\n"
        "You do NOT know which model, training method, or seed produced the solution.\n\n"
        "STRICT ADJUDICATION RULES (§7.5):\n"
        "1. You MUST choose one of ONLY THREE options:\n"
        "   - Annotator X's exact code, OR\n"
        "   - Annotator Y's exact code, OR\n"
        "   - \"AMB\" (only if both readings are genuinely equally plausible under §3-§5).\n"
        "   You may NEVER introduce a third family code not proposed by X or Y.\n"
        "2. If one annotator fell back to UNC due to span-format failure while the other gave a valid supported code matching the trace, verify whether the trace actually satisfies that code under §3-§5.\n"
        "3. Cite the exact rubric section/rule (e.g., '§3.1 F3 bright line', '§3.1 F5 bright line', '§3.1 F4 bright line', '§3.2 priority F2>F4>F5>F3>F6>F1', '§4.2', '§5 AMB').\n"
        "4. Return ONLY valid JSON: {\"code\": \"<X_code | Y_code | AMB>\", \"rule_cited\": \"<short §3-§5 citation>\", \"rationale\": \"<1-2 concise sentences>\"}\n\n"
        "=== FROZEN RUBRIC (gsm8k-rubric-v1) ===\n"
        + rubric_text
    )


def call_gemini(model: str, system_prompt: str, user_prompt: str, api_key: str, max_retries: int = 8) -> dict:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={api_key}"
    payload = {
        "systemInstruction": {"parts": [{"text": system_prompt}]},
        "contents": [{"role": "user", "parts": [{"text": user_prompt}]}],
        "generationConfig": {
            "temperature": 0.0,
            "maxOutputTokens": 1024,
            "responseMimeType": "application/json",
        },
    }
    data = json.dumps(payload).encode("utf-8")
    for attempt in range(max_retries):
        req = urllib.request.Request(
            url, data=data, headers={"Content-Type": "application/json"}, method="POST"
        )
        try:
            with urllib.request.urlopen(req, timeout=60) as resp:
                body = json.loads(resp.read().decode("utf-8"))
            text = body["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
        except urllib.error.HTTPError as e:
            err_body = ""
            try:
                err_body = e.read().decode("utf-8", errors="ignore")[:200]
            except Exception:
                pass
            if e.code in (429, 500, 502, 503, 504) and attempt + 1 < max_retries:
                time.sleep(min(30.0, (1.6 ** attempt) + random.uniform(0.1, 0.7)))
                continue
            raise RuntimeError(f"HTTP {e.code}: {err_body}")
        except Exception as e:
            if attempt + 1 < max_retries:
                time.sleep(min(20.0, (1.5 ** attempt) + random.uniform(0.1, 0.5)))
                continue
            raise RuntimeError(f"Gemini call failed: {e}")


def adjudicate_one(item: dict, system_prompt: str, model: str, api_key: str, rng_seed: int) -> dict:
    # Randomize X/Y presentation order per trace_id to eliminate position bias between A1 and A2
    r = random.Random(f"{rng_seed}:{item['trace_id']}")
    swap = r.random() < 0.5
    c1, c2 = item["a1"]["code"], item["a2"]["code"]
    s1, s2 = item["a1"].get("decisive_span", ""), item["a2"].get("decisive_span", "")
    u1, u2 = item["a1"].get("uns_rule"), item["a2"].get("uns_rule")
    if not swap:
        x_code, x_span, x_uns = c1, s1, u1
        y_code, y_span, y_uns = c2, s2, u2
    else:
        x_code, x_span, x_uns = c2, s2, u2
        y_code, y_span, y_uns = c1, s1, u1

    allowed = {c1, c2, "AMB"}
    user_prompt = (
        f"Problem:\n{item['question']}\n\n"
        f"Correct numeric answer: {item['gold_answer']}\n\n"
        f"Student solution (verbatim):\n{item['trace_text']}\n\n"
        f"Annotator X proposed: code={x_code}, decisive_span={json.dumps(x_span, ensure_ascii=False)}, uns_rule={x_uns}\n"
        f"Annotator Y proposed: code={y_code}, decisive_span={json.dumps(y_span, ensure_ascii=False)}, uns_rule={y_uns}\n\n"
        f"Allowed final codes ONLY: {sorted(allowed)}.\n"
        "Choose the code that strictly follows the frozen rubric (§3-§5) and cite the governing rule."
    )

    for attempt in range(2):
        try:
            obj = call_gemini(model, system_prompt, user_prompt, api_key)
            code = str(obj.get("code", "")).strip()
            if code in allowed:
                return {
                    "trace_id": item["trace_id"],
                    "code": code,
                    "rule_cited": str(obj.get("rule_cited", "")).strip()[:200],
                    "rationale": str(obj.get("rationale", "")).strip()[:400],
                    "a1_code": c1,
                    "a2_code": c2,
                    "swapped_xy": swap,
                    "adjudicator_model": model,
                    "invalid_fallback": False,
                }
        except Exception:
            pass
    return {
        "trace_id": item["trace_id"],
        "code": "AMB",
        "rule_cited": "§7.5 fallback",
        "rationale": "Adjudicator output invalid after retry; defaulted to AMB.",
        "a1_code": c1,
        "a2_code": c2,
        "swapped_xy": swap,
        "adjudicator_model": model,
        "invalid_fallback": True,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rubric", type=Path, required=True)
    ap.add_argument("--disagreements", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="gemini-2.5-flash")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args()

    api_key = os.environ["GEMINI_API_KEY"]
    rubric_text = args.rubric.read_text(encoding="utf-8")
    sys_prompt = build_adjudicator_system_prompt(rubric_text)
    items = [json.loads(l) for l in args.disagreements.read_text(encoding="utf-8").splitlines() if l.strip()]

    done = {}
    part = args.out.with_suffix(".part.jsonl")
    if part.exists():
        for l in part.read_text(encoding="utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done[r["trace_id"]] = r

    todo = [it for it in items if it["trace_id"] not in done]
    print(f"Adjudicating {len(todo)} remaining / {len(items)} total disagreements with {args.model} (workers={args.workers})", flush=True)

    with part.open("a", encoding="utf-8") as fh:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(adjudicate_one, it, sys_prompt, args.model, api_key, args.seed) for it in todo]
            n_done = len(done)
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                done[rec["trace_id"]] = rec
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_done += 1
                if n_done % 100 == 0 or n_done == len(items):
                    fh.flush()
                    print(f"  progress: {n_done}/{len(items)}", flush=True)

    ordered = [done[it["trace_id"]] for it in items]
    args.out.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in ordered) + "\n", encoding="utf-8")

    chose_a1 = sum(1 for r in ordered if r["code"] == r["a1_code"])
    chose_a2 = sum(1 for r in ordered if r["code"] == r["a2_code"])
    chose_amb = sum(1 for r in ordered if r["code"] == "AMB" and r["a1_code"] != "AMB" and r["a2_code"] != "AMB")
    inv = sum(1 for r in ordered if r["invalid_fallback"])
    summary = {
        "n_disagreements": len(ordered),
        "adjudicator_model": args.model,
        "chose_a1": chose_a1,
        "chose_a2": chose_a2,
        "chose_amb": chose_amb,
        "invalid_fallback": inv,
        "final_code_counts": dict(Counter(r["code"] for r in ordered)),
    }
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
