"""Shared rollout, scoring and single-update engine for the three T2 entry points."""

import argparse
import functools
import json
import math
import operator
import random
import signal
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from t2_data import (
    MODEL,
    NATURAL_CAP,
    REV,
    ROOT,
    Boundary,
    boundary,
    check_data,
    question,
    style,
    trace,
    verify,
)
from t2_estimators import (
    METHODS,
    baseline_loss,
    loss,
    reft_starts,
    shuffle_hits,
    stopping_indices,
)

G = 8
EVAL_BATCH_SIZE = 512
POINTS = (0, 6, 12, 18, 24, 36)


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False) + "\n")
    tmp.replace(path)


def read(path):
    return json.loads(Path(path).read_text())


def append(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        for entry in data:
            f.write(json.dumps(entry, allow_nan=False) + "\n")


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@contextmanager
def isolated_rng(device, seed):
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        yield


def controlled_cap(smoke):
    # A delayed smoke must have space for its nine-token prefix, opening and a continuation.
    return 12 if smoke else 64


def continuation_cap(total, forced):
    remaining = total - len(forced)
    if remaining <= 0:
        raise ValueError("Forced history exhausted the response horizon")
    return remaining


def timing_label(prefix, sequence, fire):
    n = len(prefix)
    if tuple(sequence[:n]) != tuple(prefix):
        return "deviated"
    if len(sequence) <= n or fire < 0:
        return "missed"
    return "early" if fire < n else "exact" if fire == n else "late"


def arguments(doc):
    p = argparse.ArgumentParser(description=doc)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--check-data", action="store_true")
    mode.add_argument("--sanity", action="store_true")
    p.add_argument("--output", type=Path, default=Path("results"))
    p.add_argument("--tokenizer", type=Path, default=ROOT / "tokenizer")
    a = p.parse_args()
    if a.sanity:
        a.output = a.output / "smoke"
    return a


def entry(doc, fn):
    from transformers import AutoTokenizer

    a = arguments(doc)
    tok = AutoTokenizer.from_pretrained(a.tokenizer, local_files_only=True)
    if a.check_data:
        print(json.dumps(check_data(tok)))
        return
    if a.sanity:

        def timeout(*_):
            raise TimeoutError("120-second GPU smoke deadline")

        signal.signal(signal.SIGALRM, timeout)
        signal.alarm(120)
    try:
        fn(a.output, a.sanity, lambda seed: Engine.load(tok, seed))
    finally:
        if a.sanity:
            signal.alarm(0)


@dataclass
class Sample:
    ctx: list
    forced: list
    y: list
    text: str
    lp: list
    entropy: list
    opener_p: list
    reward: int
    strategy: int


class Recorder:
    """Record behavior-policy likelihood and entropy before each token is chosen."""

    def __init__(self, openings, at, forced_first=None):
        self.openings = openings
        self.at = at
        self.forced_first = forced_first
        self.last = None
        self.lp = []
        self.h = []
        self.p = None

    def take(self, action):
        self.lp.append(self.last.gather(1, action[:, None])[:, 0].cpu())

    def __call__(self, input_ids, scores):
        if self.last is not None:
            self.take(input_ids[:, -1])
        lp = scores.float().log_softmax(-1)
        self.last = lp
        if len(self.h) == self.at and self.openings:
            self.p = lp[:, self.openings].exp().cpu()
        self.h.append((-(lp.exp() * lp).nan_to_num().sum(-1)).cpu())
        if len(self.h) == 1 and self.forced_first is not None:
            selected = self.forced_first(scores)
            scores = torch.full_like(scores, -torch.inf).scatter_(
                1, selected[:, None], 0.0
            )
        return scores


class Engine:
    def __init__(self, model, tok, seed):
        self.model = model.eval()
        self.tok = tok
        self.seed = seed
        self.device = next(model.parameters()).device
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.pad = tok.pad_token_id
        self.eos = tok.convert_tokens_to_ids("<|im_end|>")
        self.cache = {}
        self.initial = self.state()

    @classmethod
    def load(cls, tok, seed):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA required for production entry point")
        seed_all(seed)
        base = AutoModelForCausalLM.from_pretrained(
            MODEL,
            revision=REV,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to("cuda")
        base.config.use_cache = False
        seed_all(seed)
        m = get_peft_model(
            base,
            LoraConfig(
                r=16,
                lora_alpha=32,
                lora_dropout=0,
                task_type="CAUSAL_LM",
                target_modules=[
                    "q_proj",
                    "k_proj",
                    "v_proj",
                    "o_proj",
                    "gate_proj",
                    "up_proj",
                    "down_proj",
                ],
            ),
        )
        return cls(m, tok, seed)

    def state(self):
        return [p.detach().cpu().clone() for p in self.params]

    @torch.no_grad()
    def restore(self, state):
        for p, v in zip(self.params, state, strict=True):
            p.copy_(v)

    def encoding(self, row, depth):
        key = (row["id"], depth)
        if key not in self.cache:
            if depth == "natural":
                ids = self.tok.apply_chat_template(
                    [{"role": "user", "content": question(row)}],
                    tokenize=True,
                    add_generation_prompt=True,
                )
                self.cache[key] = Boundary(tuple(ids), (), ())
            else:
                self.cache[key] = boundary(self.tok, row, depth)
        return self.cache[key]

    def pack(self, seqs, left=False):
        width = max(map(len, seqs))
        data = []
        masks = []
        for s in seqs:
            pad = [self.pad] * (width - len(s))
            zeros = [0] * len(pad)
            ones = [1] * len(s)
            data.append(pad + list(s) if left else list(s) + pad)
            masks.append(zeros + ones if left else ones + zeros)
        return torch.tensor(data, device=self.device), torch.tensor(
            masks, device=self.device
        )

    @torch.no_grad()
    def draw(self, rows, depth, g=G, cap=None, forced=None, reft=None, min_tokens=0):
        if cap is None:
            cap = NATURAL_CAP if depth == "natural" else 64
        enc = [self.encoding(r, depth) for r in rows]
        prefix = [[] for _ in rows] if forced is None else forced
        contexts = [
            list(b.chat) + list(f)
            for b, f in zip(enc, prefix, strict=True)
            for _ in range(g)
        ]
        tok, mask = self.pack(contexts, left=True)
        chooser = None
        if reft:
            k, n, gen = reft

            def chooser(scores):
                ids = [
                    a
                    for i in range(0, len(scores), g)
                    for a in reft_starts(scores[i], self.tok, k, n, g, gen)
                ]
                return torch.tensor(ids, device=scores.device)

        rec = Recorder(enc[0].openings, len(enc[0].prefix) - len(prefix[0]), chooser)
        result = self.model.generate(
            input_ids=tok,
            attention_mask=mask,
            use_cache=True,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            repetition_penalty=1.0,
            max_new_tokens=cap,
            min_new_tokens=min_tokens,
            pad_token_id=self.pad,
            logits_processor=[rec],
        )
        ys = result[:, tok.size(1) :]
        rec.take(ys[:, -1])
        probs = torch.stack(rec.lp, 1).tolist()
        ent = torch.stack(rec.h, 1).tolist()
        ends = self.model.generation_config.eos_token_id
        ends = set(ends if isinstance(ends, list) else [ends]) | {self.eos}
        groups = [[] for _ in rows]
        for i, y in enumerate(ys.tolist()):
            j = i // g
            y = y[: next((t + 1 for t, v in enumerate(y) if v in ends), len(y))]
            f = list(prefix[j])
            text = self.tok.decode(
                f + y, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            ok, m = verify(text, rows[j])
            groups[j].append(
                Sample(
                    contexts[i],
                    f,
                    y,
                    text,
                    probs[i][: len(y)],
                    ent[i][: len(y)],
                    rec.p[i].tolist() if rec.p is not None else [],
                    ok,
                    m,
                )
            )
        return groups

    def vocab(self, contexts, ys):
        x, mask = self.pack([c + y for c, y in zip(contexts, ys, strict=True)])
        base = self.model.get_base_model()
        h = base.model(
            input_ids=x, attention_mask=mask, use_cache=False
        ).last_hidden_state
        active = torch.cat(
            [
                h[j, len(c) - 1 : len(c) + len(y) - 1]
                for j, (c, y) in enumerate(zip(contexts, ys))
            ]
        )
        return base.lm_head(active).float()

    def selected(self, contexts, ys):
        z = self.vocab(contexts, ys)
        target = torch.tensor(
            functools.reduce(operator.iadd, ys, []), device=self.device
        )
        return z.gather(1, target[:, None])[:, 0] - z.logsumexp(-1)

    def warm_epoch(self, rows, depth, arm, singleton, epoch, opt):
        examples = []
        for i, row in enumerate(rows):
            b = self.encoding(row, depth)
            chat = self.tok.apply_chat_template(
                [{"role": "user", "content": question(row)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            for m in "AB":
                full = self.tok.encode(
                    chat + trace(row, m, style(arm, m, i, singleton), depth),
                    add_special_tokens=False,
                )
                assert tuple(full[: len(b.chat)]) == b.chat
                examples.append((list(b.chat), full[len(b.chat) :] + [self.eos]))
        random.Random(self.seed * 13 + epoch).shuffle(examples)
        for i in range(0, len(examples), 16):
            chunk = examples[i : i + 16]
            total = sum(len(y) for _, y in chunk)
            opt.zero_grad(set_to_none=True)
            for j in range(0, len(chunk), 8):
                c, y = zip(*chunk[j : j + 8])
                (-self.selected(list(c), list(y)).sum() / total).backward()
            opt.step()

    def group_loss(self, group, row, depth, cfg, rule, theta, depths, gen, shuffle_gen):
        c = [s.ctx for s in group]
        ys = [s.y for s in group]
        lengths = list(map(len, ys))

        def pad(values):
            return torch.nn.utils.rnn.pad_sequence(values, batch_first=True)[None, :]

        def field(values):
            return pad(
                [
                    torch.tensor(v, device=self.device, dtype=torch.float32)
                    for v in values
                ]
            )

        kind = cfg["method"]
        tau = cfg.get("tau", 0.03)
        ref = None
        if kind == "kl":
            # Natural KL uses the untouched instruction model as its warm reference.
            with torch.no_grad(), self.model.disable_adapter():
                ref = self.vocab(c, ys).log_softmax(-1)
        z = self.vocab(c, ys)
        dist = z.log_softmax(-1)
        target = torch.tensor(
            functools.reduce(operator.iadd, ys, []), device=self.device
        )[:, None]
        raw = pad(z.gather(1, target)[:, 0].split(lengths))
        lp = pad(dist.gather(1, target)[:, 0].split(lengths))
        mask = field([[1.0] * n for n in lengths]).bool()
        old = field([s.lp for s in group])
        entropy = field([s.entropy for s in group])
        r = field([[s.reward for s in group]]).reshape(1, -1)
        b = self.encoding(row, depth)
        oracle = torch.tensor(
            [[max(-1, b.branch(s.forced + s.y) - len(s.forced)) for s in group]],
            device=self.device,
        )
        random_idx = None
        if rule == "random":
            if not depths:
                raise ValueError(
                    "Depth-matched control needs frozen development stopping depths"
                )
            random_idx = torch.tensor(
                [
                    [
                        depths[i]
                        for i in torch.randint(
                            len(depths), (len(group),), generator=gen
                        )
                    ]
                ],
                device=self.device,
            )
        idx = stopping_indices(entropy, mask, rule, theta, oracle, random_idx)
        if rule == "token1":
            idx = torch.where(
                torch.tensor([[bool(s.forced) for s in group]], device=self.device),
                -1,
                idx,
            )
        if kind in METHODS:
            perm = shuffle_hits(idx, shuffle_gen) if cfg.get("shuffle") else None
            value, diag = loss(
                lp,
                raw,
                mask,
                r,
                idx,
                old,
                kind,
                tau,
                cfg.get("branch_only", False),
                perm,
                cfg.get("score_only", False),
            )
            absolute = torch.where(
                idx >= 0,
                idx
                + torch.tensor([[len(s.forced) for s in group]], device=self.device),
                -1,
            )
            if depth != "natural":
                labels = Counter(
                    timing_label(b.prefix, s.forced + s.y, fire)
                    for s, fire in zip(group, absolute[0].tolist(), strict=True)
                )
                diag.update(
                    {
                        key + "_rate": labels[key] / len(group)
                        for key in ("early", "exact", "late", "missed", "deviated")
                    }
                )
            return value, diag
        h = (
            pad((-(dist.exp() * dist).sum(1)).split(lengths))
            if kind == "entropy"
            else None
        )
        kl = (
            pad((dist.exp() * (dist - ref)).sum(1).split(lengths))
            if ref is not None
            else None
        )
        return baseline_loss(kind, cfg.get("coef", 0), lp, mask, r, old, h, kl), {}

    def update(
        self,
        groups,
        rows,
        depth,
        cfg,
        rule,
        theta,
        depths,
        opt,
        gen,
        audit=False,
        shuffle_gen=None,
    ):
        opt.zero_grad(set_to_none=True)
        logs = []
        mean_sq = 0.0
        before = self.state() if audit else None
        sums = [torch.zeros_like(p) for p in self.params] if audit else None
        if shuffle_gen is None:
            shuffle_gen = torch.Generator().manual_seed(gen.initial_seed() + 1)
        for group, row in zip(groups, rows, strict=True):
            obj, diag = self.group_loss(
                group, row, depth, cfg, rule, theta, depths, gen, shuffle_gen
            )
            if audit:
                grad = torch.autograd.grad(obj, self.params)
                for s, v in zip(sums, grad):
                    s.add_(v.detach() / len(groups))
                mean_sq += sum(
                    v.square().sum(dtype=torch.float64).item() for v in grad
                ) / len(groups)
            else:
                (obj / len(groups)).backward()
            logs.append(diag)
        metrics = {k: float(np.mean([x[k] for x in logs])) for k in logs[0]}
        if audit:
            norm2 = sum(s.square().sum(dtype=torch.float64).item() for s in sums)
            for p, s in zip(self.params, sums):
                p.grad = s
            metrics.update(
                grad_mean_norm=math.sqrt(norm2),
                grad_variance_trace=max(0.0, mean_sq - norm2),
                variance_unit="per-prompt gradient, population denominator",
            )
        opt.step()
        if audit:
            after = self.state()
            metrics["adamw_update_norm"] = math.sqrt(
                sum(
                    (x - y).square().sum(dtype=torch.float64).item()
                    for x, y in zip(before, after)
                )
            )
            kls = 0.0
            nt = 0
            with torch.no_grad():
                for group in groups:
                    c = [s.ctx for s in group]
                    ys = [s.y for s in group]
                    self.restore(before)
                    old = self.vocab(c, ys).log_softmax(1)
                    self.restore(after)
                    new = self.vocab(c, ys).log_softmax(1)
                    kls += (old.exp() * (old - new)).sum(dtype=torch.float64).item()
                    nt += len(old)
            metrics["policy_KL_per_token"] = kls / nt
        tokens = sum(len(s.y) for group in groups for s in group)
        correct = sum(s.reward for group in groups for s in group)
        return dict(
            **metrics,
            tokens=tokens,
            correct=correct,
            correct_per_token=correct / tokens,
        )


def eval_batches(rows, group_size, seed):
    """Bound simultaneously decoded sequences and seed each ordered batch independently."""
    size = EVAL_BATCH_SIZE // group_size
    for i in range(0, len(rows), size):
        batch = rows[i : i + size]
        yield batch, (seed * 1000003 + batch[0]["id"]) * 8


def evaluate(e, rows, depth, seed, folder, tag, *, g=8, cap=None, theta=None):
    if cap is None:
        cap = NATURAL_CAP if depth == "natural" else 64
    counts = []
    tokens = 0
    log = []
    timing = []
    residual = []
    with isolated_rng(e.device, seed), torch.no_grad():
        for batch, draw_seed in eval_batches(rows, g, seed):
            torch.manual_seed(draw_seed)
            for row, group in zip(batch, e.draw(batch, depth, g, cap)):
                v = [0] * 5
                for s in group:
                    if s.strategy < 0:
                        v[4] += 1
                    else:
                        v[s.strategy] += 1
                        v[2 + s.strategy] += s.reward
                    tokens += len(s.y)
                    b = e.encoding(row, depth)
                    oracle = b.branch(s.y)
                    fire = next(
                        (
                            i
                            for i, h in enumerate(s.entropy[:64])
                            if theta is not None and h >= theta
                        ),
                        -1,
                    )
                    when = timing_label(b.prefix, s.y, fire)
                    timing.append(when)
                    if oracle >= 0 and s.opener_p:
                        residual.append(1 - sum(s.opener_p))
                    log.append(
                        {
                            "id": row["id"],
                            "draw_seed": draw_seed,
                            "text": s.text,
                            "first": s.y[0],
                            "length": len(s.y),
                            "reward": s.reward,
                            "strategy": s.strategy,
                            "reached_prefix": tuple(s.y[: len(b.prefix)]) == b.prefix
                            if depth != "natural"
                            else None,
                            "entropy_index": fire,
                            "known_index": oracle if depth != "natural" else None,
                            "opening_probs": s.opener_p,
                        }
                    )
                counts.append(v)
    append(folder / (tag + ".jsonl"), log)
    v = np.array(counts)
    c = v[:, 2:4]
    return {
        "ids": [r["id"] for r in rows],
        "counts": counts,
        "pass1": float(c.sum() / (len(rows) * g)),
        "passK": float((c.sum(1) > 0).mean()),
        "coverage": float((c.min(1) > 0).mean()),
        "q": (v[:, :2].sum(0) / (len(rows) * g)).tolist(),
        "tokens": tokens,
        "K": g,
        "timing": dict(Counter(timing)) if theta is not None else None,
        "mean_residual": float(np.mean(residual)) if residual else None,
        "prefix_reach": float(np.mean([r["reached_prefix"] for r in log]))
        if depth != "natural"
        else None,
    }


def forced_assay(e, rows, depth, arm, singleton, seed, folder, tag, smoke=False):
    out = []
    k = 1 if smoke else 4
    with isolated_rng(e.device, seed), torch.no_grad():
        for batch, batch_seed in eval_batches(rows, k, seed):
            bs = [e.encoding(r, depth) for r in batch]
            # Read policy opening probabilities at the common history, before the intervention.
            ctx = [list(b.chat + b.prefix) for b in bs]
            tok, mask = e.pack(ctx, left=True)
            logits = (
                e.model(
                    input_ids=tok,
                    attention_mask=mask,
                    position_ids=(mask.cumsum(1) - 1).clamp_min(0),
                    logits_to_keep=1,
                    use_cache=False,
                )
                .logits[:, -1]
                .float()
            )
            p = logits.softmax(1)[:, list(bs[0].openings)].tolist()
            for j in range(5):
                draw_seed = batch_seed + j
                torch.manual_seed(draw_seed)
                forced = [list(b.prefix + (b.openings[j],)) for b in bs]
                samples = []
                for n, (row, group) in enumerate(
                    zip(
                        batch,
                        e.draw(
                            batch,
                            depth,
                            k,
                            continuation_cap(controlled_cap(smoke), forced[0]),
                            forced,
                        ),
                    )
                ):
                    count = [0, 0]
                    parsed = disagree = 0
                    assigned = next(
                        (
                            m
                            for m in "AB"
                            if j in {style(arm, m, i, singleton) for i in range(4)}
                        ),
                        None,
                    )
                    for s in group:
                        if s.reward:
                            count[s.strategy] += 1
                        if s.strategy >= 0 and assigned:
                            parsed += 1
                            disagree += s.strategy != int(assigned == "B")
                    out.append(
                        {
                            "id": row["id"],
                            "marker": j,
                            "draw_seed": draw_seed,
                            "p": p[n][j],
                            "correct_A": count[0] / k,
                            "correct_B": count[1] / k,
                            "parsed": parsed,
                            "disagree": disagree,
                            "k": k,
                        }
                    )
                    samples.extend(
                        [
                            {
                                "id": row["id"],
                                "marker": j,
                                "draw_seed": draw_seed,
                                "forced": forced[n],
                                "y": s.y,
                                "text": s.text,
                                "reward": s.reward,
                                "strategy": s.strategy,
                            }
                            for s in group
                        ],
                    )
                append(folder / (tag + "_samples.jsonl"), samples)
    assert {(v["id"], v["marker"]) for v in out} == {
        (r["id"], j) for r in rows for j in range(5)
    }
    assert len(out) == len(rows) * 5 and all(v["k"] == k for v in out)
    save(folder / (tag + ".json"), out)
    return out


def decompose(start, end):
    a = {(r["id"], r["marker"]): r for r in start}
    b = {(r["id"], r["marker"]): r for r in end}
    if a.keys() != b.keys() or len(a) != len(start) or len(b) != len(end):
        raise ValueError("Unpaired assay rows")
    out = {}
    for m in "AB":
        selection = execution = change = initial = final = 0.0
        for k, x in a.items():
            y = b[k]
            v = x["correct_" + m]
            w = y["correct_" + m]
            selection += (y["p"] - x["p"]) * (w + v) / 2
            execution += (w - v) * (y["p"] + x["p"]) / 2
            change += y["p"] * w - x["p"] * v
            initial += x["p"] * v
            final += y["p"] * w
        n = len({k[0] for k in a})
        assert np.isclose(selection + execution, change)
        out[m] = {
            "selection": selection / n,
            "execution": execution / n,
            "change": change / n,
            "initial": initial / n,
            "final": final / n,
        }
    return out
