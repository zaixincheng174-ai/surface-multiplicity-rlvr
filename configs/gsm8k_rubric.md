# GSM8K-150 solution-method rubric and blinded annotation protocol

Applies to: Stage-2 T3 (`Qwen2.5-1.5B-Instruct`) and T4 (`Llama-3.2-3B-Instruct`) untouched GSM8K transfer evaluation, problem IDs frozen in `configs/gsm8k_150_ids.json`.

Status: frozen. The pre-test freeze is completed (§9). No further changes to this file are permitted.

---

## 1. Quantity being measured

For each problem $p$ in the fixed 150-problem set and each evaluated checkpoint, 8 rollouts are sampled at temperature 1.0 with the shared evaluation decoder.

- **Eligible trace.** A rollout whose final answer passes the exact numeric verifier. Only eligible traces are annotated. Incorrect traces are never labelled and never contribute a family.
- **Verified family.** A family label F1–F6 (§3) assigned to an eligible trace that passes the support check (§4) and is not marked ambiguous (§5).
- **coverage@8 (primary).** $\mathrm{cov}_p=1$ iff the 8 rollouts of $p$ contain verified traces from at least two different families under the primary partition (§3.3); otherwise $0$. The denominator is all 150 problems, including problems with fewer than two eligible traces and problems that admit only one natural method.
- **Unclassifiable fraction.** Among eligible traces, the fraction labelled `UNS`, `AMB` or `UNC`, reported per annotator, per arm, per seed and per model before adjudication.

Coverage is computed mechanically from per-trace labels. Annotators never judge coverage directly.

## 2. Unit of annotation and what the annotator sees

- One eligible trace at a time, with the problem text and the verified numeric answer.
- The annotator does **not** see: the arm, seed, model, checkpoint, step, the other rollouts for the same problem, the GSM8K reference rationale, or any other annotator's label.
- Traces from all arms, seeds and both models are pooled, assigned random 12-hex-digit IDs, and presented in an order shuffled with a seed fixed in §9. Special tokens and chat-template markup are stripped before presentation. Text is otherwise unaltered.
- Residual stylistic cues (for example, model-specific phrasing) cannot be removed. Their effect is checked in §7.4.

## 3. Method families

### 3.1 Definitions

A family describes the *structure of the route from the givens to the answer*, not its wording, ordering or notation. Only steps on the supported path that produces the final answer count. Abandoned attempts, side remarks and post-hoc checks do not. A criterion holds if **any one step** on that path satisfies it. The decisive step need not be the last step: a trace whose final step is an addition or subtraction is still F3, F4 or F5 if an earlier step on the path meets that criterion.

| Code | Family | Criterion (must hold for a step on the answer path) |
|---|---|---|
| **F2** | Algebraic equation | A symbol (or named unknown) stands for an unknown quantity, an equation is written in which that unknown is **not already isolated**, and the answer is obtained by transforming the equation (inverse operations on both sides, substitution, or solving a system). |
| **F4** | Working backwards | Without an equation in an unknown, the trace recovers an earlier or initial quantity by starting from a later state (final amount, total after changes) and **inverting the problem's stated operations** in reverse order. **Bright line:** the asked quantity is the *input* of an operation the problem describes (a change over time, a stated transformation, or a miscount), and the trace applies the *inverse* of that operation to its *output*. The output may be stated or computed first (for example, a future age computed from the givens, then the elapsed years subtracted). A distorted total counts as a later state: undoing a miscount (subtracting double-counted items, adding uncounted items) to recover the true count is F4. Applying the problem's operations in their stated direction, from the earlier state to the later one, is F1. |
| **F5** | Complement | The trace computes a quantity that the problem neither states nor asks for, which together with the asked quantity partitions a stated or computed whole, and obtains the answer as *whole − complement*. The complement must have the **same kind and unit as the answer** (count, money, time, length …). **Bright line:** the complement's size must be computed as a *share of that same whole*: a stated fraction or percentage of the whole (for example $30\%$ of the whole), or a sum of such shares. Subtracting from a total a count the problem states, or a sum of counts each stated or computed from a quantity other than the whole (for example removals given per subgroup), is F1. Subtracting percentages or fractions is never F5 (see F3). |
| **F3** | Rate, ratio or scale factor | The trace computes a per-unit rate, unit value, ratio or scale factor that is **not stated in the problem** and applies it to a different quantity, or sets up a proportion $a/b=c/d$. Converting a stated percentage to a decimal and multiplying is F3 only if the percentage or fraction used is itself derived (for example $100\%-40\%=60\%$) or a new unit value is formed. **Bright line:** a rate is *stated* if the problem gives it per unit (a price per pound, a weight per item, a speed in miles per hour). Multiplying or dividing by a stated rate, including dividing a total by it to recover an amount, is F1. F3 requires forming a new rate, ratio or scale factor and then applying it: dividing two given quantities (distance ÷ time), combining stated rates into a net rate (gain per day minus loss per night), or deriving a fraction ($1-20\%=80\%$). |
| **F6** | Enumeration or trial | The answer is reached by listing cases, tabulating successive states period by period, or testing trial values against a stated condition until one satisfies it. |
| **F1** | Forward arithmetic chain | None of the above: each step applies one operation to given or previously computed quantities, moving forward from the givens to the asked quantity. |

### 3.2 Decision order

Apply the criteria in this order and stop at the first that holds:

1. Not eligible → not annotated.
2. Support check fails (§4) → `UNS`.
3. F2 → F4 → F5 → F3 → F6 → F1.
4. If a criterion "holds" only under a reading that the annotator considers no more plausible than another reading that leads to a different code → `AMB` (§5).
5. Not a mathematical route at all (answer stated with no derivation, pure restatement, non-mathematical text) → `UNC`.

The order is fixed so that two annotators applying the same tests reach the same code. It is not a ranking of quality.

### 3.3 Partitions

- **Primary partition:** six families {F1}, {F2}, {F3}, {F4}, {F5}, {F6}.
- **Coarse partition (pre-registered sensitivity):** {F1}, {F2, F4}, {F3}, {F5}, {F6}. F2 and F4 both invert stated relations, so their separation is the one most likely to be contested.

### 3.4 Differences that never make two traces distinct

All of the following stay within one family:

- order of commutative or independent operations; combining or splitting arithmetic steps;
- distributive regrouping, for example $(a+b)c$ versus $ac+bc$;
- naming a computed quantity with a letter (`let x = 3 × 5 = 15` is F1, not F2);
- units, rounding, number formatting, verbal versus symbolic presentation;
- different but equivalent decimal or fraction forms;
- a final verification step appended after the answer has been reached.

## 4. Support check (`UNS`)

An eligible trace is `UNS` if **any** of the following holds on the path that produces the final answer:

1. **Unsourced number.** A number is used that is neither given in the problem, nor computed earlier in the trace, nor one of these standard constants: 60 (s/min, min/h), 24 (h/day), 7 (days/week), 12 (items/dozen, months/year), 52 (weeks/year), 365 (days/year), 100 (per cent), 1000 (metric prefixes), 2 (pair, half, double), 4 (quarter).
2. **Arithmetic error.** A stated computation is wrong, whether or not the final answer is correct (for example errors that cancel, or an error followed by an unexplained jump to the right number).
3. **Missing derivation.** The final answer appears without a chain connecting it to the givens, or after a chain that produces a different number.
4. **Silent repair.** A wrong intermediate value is replaced by a correct one without an explicit statement of the correction. An explicit correction ("that is wrong; it should be …") followed by a supported chain is allowed, and only the corrected chain is classified.
5. **Unjustified guess.** A value is asserted without being checked against the problem's conditions. Checked trial values are F6, not `UNS`.
6. **Misread problem.** The chain solves a different problem that happens to yield the same number.

Rounding of intermediate values is allowed only if the problem implies whole units or the rounding does not change any later value used.

## 5. Ambiguity (`AMB`)

Label `AMB` when, after the decision order of §3.2:

- two readings of the answer path lead to different codes and neither is more plausible (for example, it is unclear whether a subtraction undoes a stated operation, F4, or removes a complement, F5);
- the answer path cannot be identified because the trace contains two complete routes and it is unclear which produced the stated answer;
- the trace uses two families for two indispensable sub-results and the decision order still gives no single first-satisfied criterion because a step is unreadable.

A trace with two complete, separately supported routes in sequence is **not** ambiguous: label the first complete route and set the flag `second_route` with the code of the second. `second_route` does not count toward primary coverage (§7.3).

## 6. Constructed calibration examples

These examples are written for this rubric and are **not** GSM8K items. They are illustrative only. Calibration uses the development set of §8.

**E1. Complement versus scale.** *"In a class of 50 students, 40% failed a test. How many passed?"*
- $50\times0.4=20$ failed; $50-20=30$ → **F5** (complement is a count, like the answer).
- $100\%-40\%=60\%$; $0.6\times50=30$ → **F3** (derived fraction applied as a scale factor; the subtraction is on percentages, not counts).
- `let p = passed; p = 50 − 20 = 30` after computing 20 failed → **F5** (the letter names a computed quantity; §3.4).

**E2. Equation versus working backwards versus forward.** *"Mia doubled her savings and then spent \$15, leaving \$45. How much did she start with?"*
- $2x-15=45\Rightarrow 2x=60\Rightarrow x=30$ → **F2**.
- $45+15=60$ before spending; $60/2=30$ → **F4**.
- Trying $x=20$: $25\neq45$; $x=30$: $45$ ✓ → **F6**.

**E3. Unit rate versus forward chain.** *"5 notebooks cost \$20. How much do 8 notebooks cost?"*
- $20/5=4$ per notebook; $8\times4=32$ → **F3**.
- $8/5=1.6$; $1.6\times20=32$ → **F3** (same family: scale factor).
- This problem admits essentially one family. It still counts in the denominator.

**E4. Unsupported.** *E3 again:* "Each notebook is \$4, so 8 cost \$32." The value 4 is not derived → **UNS** (rule 4.1).

**E5. Tabulation.** *"A tank holds 10 L and gains 3 L each hour. After how many hours does it first hold more than 20 L?"*
- Listing 13, 16, 19, 22 → 4 hours → **F6**.
- Gap $20-10=10$; $10/3=3.33$, so 4 hours → **F1** (forward operations on givens; no new rate or scale factor is formed and applied elsewhere).
- $10+3h>20\Rightarrow h>3.33\Rightarrow h=4$ → **F2**.

**E6. Stated versus derived rates.**
- *"A printer prints 12 pages in 3 minutes. How many pages does it print in 20 minutes?"* $12/3=4$ pages per minute; $4\times20=80$ → **F3** (new rate formed from two given quantities).
- *"A printer prints 4 pages per minute. Paper costs \$0.05 per page, and a job's paper cost \$2. How many minutes did the job take?"* $2/0.05=40$ pages; $40/4=10$ → **F1** (both divisors are stated rates).
- *"A pool gains 5 L per hour from a hose and loses 2 L per hour to a leak. How many hours until it has gained 30 L?"* $5-2=3$ L per hour; $30/3=10$ → **F3** (net rate formed from two stated rates).

**E7. Complement versus subtracting stated or subgroup removals.**
- *"A shop had 80 mugs and sold 25% of them. How many are left?"* $80\times0.25=20$; $80-20=60$ → **F5** (the subtracted count is a share of the same whole).
- Same problem: $100\%-25\%=75\%$; $0.75\times80=60$ → **F3**.
- *"A shop had 80 mugs, 30 blue and 50 white. It sold 1/3 of the blue mugs and 8 white mugs. How many are left?"* $30/3=10$; $10+8=18$; $80-18=62$ → **F1** (10 is a share of the blue mugs, not of the 80, and 8 is stated).

**E8. Working backwards from a computed later state or a miscount.**
- *"In 3 years, Ana will be twice as old as her brother, who is 9 now. How old is Ana now?"* $2\times(9+3)=24$; $24-3=21$ → **F4** (the later age is computed, then the elapsed years are undone).
- Same problem: let $a$ be Ana's age now; $a+3=24\Rightarrow a=21$ → **F2**.
- *"Leo counted 45 books, but he counted 4 books twice and missed 6. How many books are there?"* $45-4+6=47$ → **F4** (undoes the miscount to recover the true count).
- *"Leo had 45 books, gave away 4 and bought 6. How many does he have now?"* $45-4+6=47$ → **F1** (same arithmetic, but it applies the stated changes forward).

## 7. Two-annotator blinded scoring and agreement

### 7.1 Annotators

- **A1 and A2**: two annotators from different model families, each identified by exact model name, version or snapshot, and decoding settings (temperature 0, fixed max output length) recorded in §9 before any test trace is annotated. Each receives the annotator instructions of §10 verbatim, with this rubric's §3–§6 inlined.
- **Human auditor H**: labels a stratified random sample of eligible traces (stratified by model × arm; sample size fixed in §9, default 200) under the same blinding, without access to A1/A2 labels.
- **Adjudicator**: a human, blind to arm, seed and model, who sees both A1 and A2 labels and their quoted spans only for disagreements.

### 7.2 Output format and mechanical validation

Each annotator returns, per trace, JSON with fields:

```json
{"trace_id": "…", "code": "F1|F2|F3|F4|F5|F6|UNS|AMB|UNC",
 "decisive_span": "<verbatim substring of the trace>",
 "uns_rule": "4.1–4.6 or null", "amb_reason": "string or null",
 "second_route": "F1–F6 or null"}
```

- `decisive_span` must be an exact substring of the presented trace and must contain the step that satisfied the chosen criterion (or the failing step for `UNS`).
- Invalid JSON, a code outside the set, or a span that is not a substring → one re-query with the same input. A second failure is recorded as `UNC` for that annotator and counted in the invalid-output rate, reported separately.

### 7.3 Agreement statistics (pre-adjudication)

All statistics below use A1 and A2 labels **before** adjudication.

1. **Trace-level Cohen's κ** over the nine codes {F1–F6, UNS, AMB, UNC}, on all eligible traces:
   $$\kappa=\frac{p_o-p_e}{1-p_e},\qquad p_o=\sum_kn_{kk}/n,\qquad p_e=\sum_k\frac{n_{k\cdot}n_{\cdot k}}{n^2}.$$
2. **κ on the family label restricted to traces both annotators label F1–F6**, and **κ on the binary verified / not verified** decision. These separate disagreement about method from disagreement about support.
3. **κ under the coarse partition** (§3.3).
4. **Problem-level κ** on the derived binary $\mathrm{cov}_p$, per checkpoint, pooled over checkpoints.
5. With each κ, report $p_o$, the marginal distributions, the full 9×9 confusion matrix, and the prevalence- and bias-adjusted κ (PABAK $=2p_o-1$ for the binary items). F1 is expected to dominate, and a dominant category can depress κ at high raw agreement.
6. **Uncertainty**: 95% percentile bootstrap intervals with 10,000 resamples of **problems** (all traces of a resampled problem move together), seed fixed in §9.
7. **Human audit**: κ(H, A1), κ(H, A2) and κ(H, adjudicated) on the audit sample.

### 7.4 Blinding checks

- Report κ separately for Qwen and Llama traces and for each arm. A material gap between strata is reported as a limitation of blinding, not corrected.
- Report the per-arm distribution of codes for each annotator.

### 7.5 Adjudication and final labels

- Agreements stand. Disagreements go to the adjudicator, who chooses one of the two codes or `AMB`, citing the rule in §3–§5. The adjudicator may not introduce a third family code.
- **Primary coverage@8** uses adjudicated labels.
- **Pre-registered sensitivity analyses**, all reported alongside the primary value:
  - coverage@8 from A1 alone and from A2 alone;
  - *strict* coverage@8, counting a family only for traces both annotators labelled identically before adjudication;
  - coverage@8 under the coarse partition;
  - coverage@8 additionally counting `second_route` codes;
  - coverage@8 restricted to problems judged multi-method in the pre-pass of §7.6.

### 7.6 Problem pre-pass (before any trace is seen)

From the problem text alone, A1 and A2 each list the families in which a supported solution is possible. A problem is *multi-method* if both annotators list at least two families under the primary partition. This pre-pass defines the subset for the last sensitivity analysis only. It does not change the primary denominator of 150. Agreement on the pre-pass is reported as κ on the multi-method indicator.

### 7.7 Use in the claim rule

GSM8K coverage@8 enters the Stage-2 mitigation claim only if, for the primary partition:

- trace-level κ (item 1 of §7.3) has a bootstrap lower bound $\ge0.60$; and
- the pre-adjudication unclassifiable fraction is $\le0.20$ for every arm, model and annotator.

Otherwise, GSM8K coverage@8 is reported as descriptive, with the agreement statistics, and the transfer claim rests on pass@1 and pass@8 only. The paired-seed inference and decision thresholds are those of the experiment plan (one-sided 95% paired-$t$ lower bounds against `+5.0` pp coverage@8 and `−2.0` pp pass@1), unchanged.

## 8. Development and freeze procedure

1. **Development set.** 40 problems from the GSM8K **train** split, disjoint from the 150 test IDs, drawn with a fixed seed. Traces: 8 rollouts per problem from the warm `Qwen2.5-1.5B-Instruct` and `Llama-3.2-3B-Instruct` checkpoints before RL. No trained-arm traces are used.
2. **Calibration.** A1, A2 and one human annotate the development traces under §2 blinding. Wording in §3–§6 and §10 may be revised only to resolve recorded disagreements. Every revision is logged with the disagreement that motivated it.
3. **Freeze.** After the last revision, the development κ values (all items of §7.3) are recorded. The SHA-256 of this file and of the exact annotator prompt are written into §9, and the file is committed before any test trace is generated or decoded for annotation.
4. **After freeze**, test traces are generated, verified and annotated. No rubric change is permitted. Any problem discovered during test annotation is reported as a limitation in the paper.

### 8.1 Calibration revision log

Only development traces (GSM8K train split) were used. No test-set item, trace or label informed any revision.

**Revision R1 (2026-12-04).**
- *Calibration run:* 280 eligible warm-checkpoint traces (60 Qwen, 220 Llama) over 39 of the 40 development problems. A1 was `gpt-4.1-mini-2025-04-14` and A2 was recorded as `deepseek-flash`; both were blinded.
- *Pre-revision agreement:* $p_o=0.811$ and 9-class κ $=0.564$ (95% CI $[0.342,0.728]$). Family κ on traces both labelled F1–F6 was $0.690$.
- *Records:* `refine-logs/rubric_dev_cal/agreement_stats.json` and `disagreements.jsonl`, with 53 disagreements.

| Pattern (count of 53) | Development problems (train IDs) | Revision | Implied label |
|---|---|---|---|
| A1 `span_not_substring` fallback to `UNC` (21). Spans were multi-line, reformatted or empty after retry. | 21 traces across many problems: 18 of A2's labels were F1, 2 were F2, 1 was F3 | §10 rule 6: one single-line verbatim excerpt of at most 120 characters, copied exactly | Removes the fallback; no family change |
| F1 vs F5 (11) | 4857 pigeons ($30\%$ of 280 eaten, $280-84$), 6 traces; 2889 RSVP ($166+18=184$, $200-184$), 3 traces; 3828 guests ($50-(3+4)$), 2 traces | §3.1 F5 bright line: the complement must be a share of the same whole; stated or subgroup-derived removals are F1. §6 E7 | 4857 and 2889 → F5; 3828 → F1 |
| F1 vs F3 (10) | 7311 ($10/4=2.5$ miles per minute), 4 traces; 64 ($1-20\%=80\%$), 2 traces; 7211 (net $6-2=4$ feet per day), 1 trace; 1668 ($\$60/\$4$ per pound, $15/1.5$ pounds per rock), 3 traces | §3.1 F3 bright line on stated versus derived rates. §3.1 preamble and §10 rule 3: any step on the answer path can be decisive. §6 E6 | 7311, 64 and 7211 → F3; 1668 → F1 |
| F1 vs F4 (9) | 4016 Mary's miscount ($60-7+3$), 6 traces; 1672 Ophelia ($4\times10=40$, $40-2$), 3 traces | §3.1 F4 bright line: invert the operation whose input is asked; the later state may be computed; a miscount is a later state. §6 E8 | 4016 and 1672 → F4 |
| Other (2) | 2889: F5 vs F3 ($100\%-92\%=8\%$, then $8\%$ of 200), 1 trace; 2747: A2 empty-span fallback, 1 trace | No separate revision. The existing F3 text already gives F3 for 2889. The §10 rule 6 change covers 2747 | 2889 → F3 |

The "implied label" column states how the revised wording classifies the recorded traces. It is a consistency check on the wording, not an adjudication.

The post-revision blinded calibration run and its development κ values are recorded in §9 at freeze.

## 9. Freeze record (to be completed at freeze)

| Field | Value |
|---|---|
| Rubric file SHA-256 | 3afc0b7e4e282da005dd097afc615663efdca1849548be85a35e4a2407ee96e3 |
| Annotator prompt SHA-256 | 35338c93f52dcf1ab3d3ee803fc1448f1aecb9c26cf7d9db2be49594e961ec03 |
| A1 model, version, decoding | OpenAI gpt-4.1 (snapshot gpt-4.1-2025-04-14), temperature=0, max_tokens=320, json_object |
| A2 model, version, decoding | DeepSeek deepseek-chat (snapshot deepseek-flash), temperature=0, max_tokens=320, json_object |
| Human auditor sample size and stratification seed | 200 stratified by model x arm, seed 20261210 |
| Presentation shuffle seed | 20261208 |
| Bootstrap seed | 20261209 |
| Development problem IDs and seed | 40 GSM8K train IDs in configs/gsm8k_splits.json (dev_seed=20261204) |
| Development κ (items 1–4 of §7.3) | item1=0.8609 [0.7448, 0.9479] (po=0.9357); item2a=0.8932 [0.7790, 0.9749] (n=274); item2b=0.2813 (po=0.9821, PABAK=0.9643); item3=0.8568 [0.7427, 0.9458]; item4=0.6349 (po=0.9403, PABAK=0.8806, n=67) |
| Freeze commit | refs/tags/gsm8k-rubric-v1 |

## 10. Annotator instructions (inlined verbatim into the annotator prompt)

> You will see one grade-school math word problem, its correct numeric answer, and one solution written by a student. The solution's final answer is already known to be correct. Your task is to classify **how** the solution reaches the answer, not whether it is well written.
>
> 1. Read the solution and identify the steps that actually produce the final answer. Ignore abandoned attempts, side remarks and checks made after the answer.
> 2. Check support (rules 4.1–4.6). If any rule is violated on those steps, output `UNS` with the rule number.
> 3. Otherwise test the criteria in this order and output the first that holds: F2, F4, F5, F3, F6, F1 (definitions and bright lines in §3.1, exclusions in §3.4). A criterion holds if any one step on the answer path meets it, not only the last step.
> 4. If two readings are equally plausible and lead to different codes, output `AMB` and say which two codes and why.
> 5. If the text contains no mathematical route, output `UNC`.
> 6. Copy into `decisive_span` **one short excerpt** of the solution showing the step that decided your code: a single line of the solution, **at most 120 characters, with no line breaks**. Copy the characters exactly as they appear, including spaces, symbols, LaTeX commands and markdown. Do not retype, reformat, join lines, shorten with "…", or correct anything. If the deciding computation spans several lines, copy only the one line that contains the decisive operation. If that line is longer than 120 characters, copy a contiguous part of it that contains the operation.
> 7. If the solution contains a second complete and supported route after the first, give its code in `second_route`.
>
> Return only the JSON object specified in §7.2.
