"""Free-response GSM8K/SVAMP engine, using the frozen controlled-T2 objectives."""

from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
import json
import math
from pathlib import Path
import random
import statistics

import numpy as np
import torch
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer

from t3_data import prompt, verify
from t3_estimators import (
    ENTROPY_WINDOW,
    METHODS,
    baseline_loss,
    loss,
    reft_starts,
    stopping_indices,
    threshold_from_maxima,
)

from t3_config import MODELS, TARGET_MODULES, G, CAP, PROMPTS, EVAL_SEQUENCES


def read(path):
    return json.loads(Path(path).read_text())


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, allow_nan=False, indent=2) + "\n")
    tmp.replace(path)


def write_lines(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as f:
        for r in rows:
            print(json.dumps(r, ensure_ascii=False, allow_nan=False), file=f)
    tmp.replace(path)


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@contextmanager
def isolated_rng(device, seed):
    with torch.random.fork_rng(devices=[device] if device.type == "cuda" else []):
        torch.manual_seed(seed)
        yield


def first_hit(entropy, theta):
    if theta is None:
        return None
    return next(
        (i for i, h in enumerate(entropy[:ENTROPY_WINDOW], 1) if h >= theta), None
    )


def firing(indices):
    hits = [i for i in indices if i is not None]
    return dict(
        firing_rate=len(hits) / len(indices),
        mean_firing_depth=statistics.mean(hits) if hits else None,
        firing_depth_quantiles=dict(
            zip(("q25", "q50", "q75"), np.quantile(hits, [0.25, 0.5, 0.75]).tolist())
        )
        if hits
        else None,
    )


@dataclass
class Sample:
    ctx: list
    y: list
    text: str
    lp: list
    entropy: list
    parsed: str | None
    reward: int


class Recorder:
    """Record pre-action policy entropy and selected-token likelihood without retaining vocabulary histories."""

    def __init__(self, chooser=None):
        self.last = None
        self.h = []
        self.lp = []
        self.chooser = chooser

    def take(self, action):
        self.lp.append(self.last.gather(1, action[:, None])[:, 0].cpu())

    def __call__(self, input_ids, scores):
        if self.last is not None:
            self.take(input_ids[:, -1])
        lp = scores.float().log_softmax(-1)
        self.last = lp
        self.h.append((-(lp.exp() * lp).nan_to_num().sum(-1)).cpu())
        if len(self.h) == 1 and self.chooser:
            picked = self.chooser(scores)
            return torch.full_like(scores, -torch.inf).scatter_(1, picked[:, None], 0.0)
        return scores


class Engine:
    def __init__(self, model, tok, stage, seed):
        self.model = model.eval()
        self.tok = tok
        self.stage = stage
        self.seed = seed
        self.device = next(model.parameters()).device
        self.params = [p for p in model.parameters() if p.requires_grad]
        self.initial = [p.detach().cpu().clone() for p in self.params]
        self.cache = {}

    @classmethod
    def load(cls, stage, seed):
        if not torch.cuda.is_available():
            raise RuntimeError("A bound CUDA lease is required")
        repo, rev = MODELS[stage]
        seed_all(seed)
        tok = AutoTokenizer.from_pretrained(repo, revision=rev, local_files_only=True)
        if tok.pad_token_id is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            repo,
            revision=rev,
            local_files_only=True,
            torch_dtype=torch.bfloat16,
            attn_implementation="sdpa",
        ).to("cuda")
        model.config.use_cache = False
        model = get_peft_model(
            model,
            LoraConfig(
                task_type="CAUSAL_LM",
                r=16,
                lora_alpha=32,
                lora_dropout=0.0,
                target_modules=TARGET_MODULES,
            ),
        )
        return cls(model, tok, stage, seed)

    @torch.no_grad()
    def reset(self):
        for p, v in zip(self.params, self.initial, strict=True):
            p.copy_(v)

    def context(self, row):
        key = row["id"]
        if key not in self.cache:
            self.cache[key] = self.tok.apply_chat_template(
                [{"role": "user", "content": prompt(row)}],
                tokenize=True,
                add_generation_prompt=True,
            )
        return self.cache[key]

    def pack(self, seqs, left=False):
        width = max(map(len, seqs))
        pad = self.tok.pad_token_id
        values = []
        masks = []
        for s in seqs:
            n = width - len(s)
            values.append([pad] * n + s if left else s + [pad] * n)
            masks.append([0] * n + [1] * len(s) if left else [1] * len(s) + [0] * n)
        return torch.tensor(values, device=self.device), torch.tensor(
            masks, device=self.device
        )

    @torch.no_grad()
    def draw(self, rows, g=G, cap=CAP, reft=None, min_tokens=0, prompt_width=None):
        ctx = [self.context(r) for r in rows for _ in range(g)]
        if prompt_width is not None:
            # Resource probe only: active dev-token padding exercises full attention and
            # is retained in Sample.ctx for the teacher-forced backward pass.
            special = set(self.tok.all_special_ids)
            if any(len(c) > prompt_width for c in ctx):
                raise ValueError("Stress width below prompt length")
            ctx = [
                c[:1]
                + [next(t for t in c if t not in special)] * (prompt_width - len(c))
                + c[1:]
                for c in ctx
            ]
        ids, mask = self.pack(ctx, left=True)

        def choose(scores):
            k, n, gen = reft
            picked = [
                a
                for j in range(0, len(scores), g)
                for a in reft_starts(scores[j], self.tok, k, n, g, gen)
            ]
            return torch.tensor(picked, device=self.device)

        rec = Recorder(choose if reft else None)
        output = self.model.generate(
            input_ids=ids,
            attention_mask=mask,
            use_cache=True,
            do_sample=True,
            temperature=1.0,
            top_p=1.0,
            top_k=0,
            repetition_penalty=1.0,
            max_new_tokens=cap,
            min_new_tokens=min_tokens,
            pad_token_id=self.tok.pad_token_id,
            logits_processor=[rec],
        )
        ys = output[:, ids.size(1) :]
        rec.take(ys[:, -1])
        lps = torch.stack(rec.lp, 1).tolist()
        ent = torch.stack(rec.h, 1).tolist()
        end = self.model.generation_config.eos_token_id
        ends = set(end if isinstance(end, list) else [end])
        groups = [[] for _ in rows]
        for j, y in enumerate(ys.tolist()):
            n = next((i + 1 for i, v in enumerate(y) if v in ends), len(y))
            y = y[:n]
            text = self.tok.decode(
                y, skip_special_tokens=True, clean_up_tokenization_spaces=False
            )
            parsed, reward = verify(text, rows[j // g]["gold"])
            groups[j // g].append(
                Sample(ctx[j], y, text, lps[j][:n], ent[j][:n], parsed, reward)
            )
        return groups

    def vocab(self, group):
        ids, mask = self.pack([s.ctx + s.y for s in group])
        base = self.model.get_base_model()
        h = base.model(
            input_ids=ids, attention_mask=mask, use_cache=False
        ).last_hidden_state
        active = torch.cat(
            [
                h[i, len(s.ctx) - 1 : len(s.ctx) + len(s.y) - 1]
                for i, s in enumerate(group)
            ]
        )
        return base.lm_head(active).float()

    def distributions(self, group):
        with torch.no_grad(), self.model.disable_adapter():
            ref = self.vocab(group).log_softmax(-1)
        logits = self.vocab(group)
        dist = logits.log_softmax(-1)
        return logits, dist, ref

    @torch.no_grad()
    def kl_sum(self, group):
        _, dist, ref = self.distributions(group)
        return (dist.exp() * (dist - ref)).sum(-1).sum().item()

    def group_loss(self, group, cfg, theta):
        method = cfg["method"]
        z, dist, ref = self.distributions(group)
        lengths = [len(s.y) for s in group]

        def pad(values):
            return torch.nn.utils.rnn.pad_sequence(values, batch_first=True)[None, :]

        def field(seqs):
            return pad(
                [torch.tensor(s, device=self.device, dtype=torch.float32) for s in seqs]
            )

        target = torch.tensor([t for s in group for t in s.y], device=self.device)[
            :, None
        ]
        lp = pad(dist.gather(1, target)[:, 0].split(lengths))
        raw = pad(z.gather(1, target)[:, 0].split(lengths))
        old = field([s.lp for s in group])
        mask = field([[1] * n for n in lengths]).bool()
        h = field([s.entropy for s in group])
        idx = stopping_indices(
            h, mask, "entropy", threshold=theta if theta is not None else math.inf
        )
        r = torch.tensor(
            [[s.reward for s in group]], device=self.device, dtype=torch.float32
        )
        with nullcontext() if method == "kl" else torch.no_grad():
            kl = (dist.exp() * (dist - ref)).sum(-1)
        if method in METHODS:
            obj, diag = loss(lp, raw, mask, r, idx, old, method, cfg.get("tau", 0.05))
        else:
            entropy = (
                pad((-(dist.exp() * dist).sum(-1)).split(lengths))
                if method == "entropy"
                else None
            )
            obj = baseline_loss(
                method,
                cfg.get("coef", 0),
                lp,
                mask,
                r,
                old,
                entropy,
                pad(kl.split(lengths)) if method == "kl" else None,
            )
            diag = dict(ess=float(len(group)), floor_hit_rate=0.0)
        return obj, diag, kl.detach().sum().item()

    def update(self, groups, cfg, theta, opt):
        opt.zero_grad(set_to_none=True)
        diags = []
        total_kl = 0.0
        for group in groups:
            obj, diag, k = self.group_loss(group, cfg, theta)
            (obj / len(groups)).backward()
            diags.append(diag)
            total_kl += k
        opt.step()
        samples = [s for g in groups for s in g]
        nt = sum(len(s.y) for s in samples)
        return dict(
            tokens=nt,
            reward=statistics.mean(s.reward for s in samples),
            mean_response_length=nt / len(samples),
            kl_to_base=total_kl / nt,
            ess=statistics.mean(d["ess"] for d in diags),
            floor_hit_rate=statistics.mean(d["floor_hit_rate"] for d in diags),
            **firing([first_hit(s.entropy, theta) for s in samples]),
        )


def collect(
    e,
    rows,
    seed,
    arm,
    g=G,
    cap=CAP,
    theta=None,
    *,
    keep_entropy=False,
    measure_kl=False,
):
    out = []
    kl = 0.0
    with isolated_rng(e.device, seed):
        for i in range(0, len(rows), max(1, EVAL_SEQUENCES // g)):
            batch = rows[i : i + max(1, EVAL_SEQUENCES // g)]
            torch.manual_seed(seed * 1009 + i)
            groups = e.draw(batch, g, cap)
            for row, group in zip(batch, groups, strict=True):
                if measure_kl:
                    kl += e.kl_sum(group)
                for k, s in enumerate(group):
                    item = dict(
                        model=MODELS[e.stage][0],
                        revision=MODELS[e.stage][1],
                        problem_id=row["id"],
                        source_index=row["index"],
                        seed=e.seed,
                        arm=arm,
                        rollout_index=k,
                        sampling_seed=seed * 1009 + i,
                        question=row["question"],
                        raw_text=s.text,
                        verified_reward=s.reward,
                        gold_answer=row["gold"],
                        parsed_answer=s.parsed,
                        response_length=len(s.y),
                        entropy_hit_index=first_hit(s.entropy, theta),
                    )
                    if keep_entropy:
                        item["pre_token_entropy"] = s.entropy[:ENTROPY_WINDOW]
                    out.append(item)
    return out, (kl / sum(r["response_length"] for r in out) if measure_kl else None)


def metrics(rows, k=G):
    grouped = {}
    for r in rows:
        by_index = grouped.setdefault(r["problem_id"], {})
        if r["rollout_index"] in by_index:
            raise ValueError("Duplicate rollout")
        by_index[r["rollout_index"]] = r["verified_reward"]
    if not grouped or any(set(g) != set(range(k)) for g in grouped.values()):
        raise ValueError("Incomplete evaluation")
    tokens = sum(r["response_length"] for r in rows)
    return dict(
        problems=len(grouped),
        rollouts=len(rows),
        tokens=tokens,
        pass1=statistics.mean(r["verified_reward"] for r in rows),
        pass8=statistics.mean(max(g.values()) for g in grouped.values()),
        k=k,
        mean_response_length=tokens / len(rows),
        **firing([r["entropy_hit_index"] for r in rows]),
    )


def evaluate(e, rows, seed, arm, path, theta, g=G, cap=CAP, measure_kl=False):
    data, kl = collect(e, rows, seed, arm, g, cap, theta, measure_kl=measure_kl)
    write_lines(path, data)
    return metrics(data, g) | {"kl_to_base": kl}


def calibrate(e, split, folder, g=G, cap=CAP):
    dev, _ = collect(e, split["dev_select"], 6001, "base", g, cap, keep_entropy=True)
    theta = threshold_from_maxima([max(r["pre_token_entropy"]) for r in dev])
    for r in dev:
        r["entropy_hit_index"] = first_hit(r["pre_token_entropy"], theta)
    write_lines(folder / "dev_select_qwen_base.jsonl", dev)
    result = dict(
        theta=theta,
        window=ENTROPY_WINDOW,
        max_new_tokens=cap,
        group_size=g,
        unit="nats",
        model=list(MODELS["t3"]),
        source="dev_select",
        dev_ids=[r["id"] for r in split["dev_select"]],
        base=metrics(dev, g),
    )
    save(folder / "theta_nat.json", result)
    return result


def train_budget(
    e, rows, cfg, theta, budget, path, *, group=G, maxlen=CAP, prompts=PROMPTS
):
    """Every sampled decision counts, including REFT openers and an unapplied sub-group tail."""
    path.mkdir(parents=True, exist_ok=True)
    seed_all(e.seed)
    rng = np.random.default_rng(e.seed)
    gen = torch.Generator().manual_seed(e.seed + 17)
    opt = torch.optim.AdamW(e.params, lr=cfg["lr"], weight_decay=0.01)
    used = applied = updates = tail = 0
    with (path / "train.jsonl").open("w") as log:
        while used < budget:
            left = budget - used
            if left < group:
                row = rows[int(rng.integers(len(rows)))]
                gp = e.draw([row], left, 1)[0]
                tail = sum(len(s.y) for s in gp)
                assert tail == left
                print(
                    json.dumps(
                        dict(
                            tail=True,
                            model=MODELS[e.stage][0],
                            revision=MODELS[e.stage][1],
                            problem_id=row["id"],
                            tokens=tail,
                            y=[s.y for s in gp],
                        )
                    ),
                    file=log,
                    flush=True,
                )
                used += tail
                continue
            n = min(prompts, len(rows), left // group)
            cap = min(maxlen, left // (n * group))
            # Paired seeds replay the prompt sequence; the exact realized token budgets can end at different steps.
            batch = [rows[i] for i in rng.choice(len(rows), n, replace=False)]
            reft = (cfg["k"], cfg["n"], gen) if cfg["method"] == "reft" else None
            groups = e.draw(batch, group, cap, reft=reft)
            stats = e.update(groups, cfg, theta, opt)
            assert 0 < stats["tokens"] <= left
            used += stats["tokens"]
            applied += stats["tokens"]
            updates += 1
            print(
                json.dumps(
                    dict(
                        update=updates,
                        ids=[r["id"] for r in batch],
                        cap=cap,
                        y=[[s.y for s in gp] for gp in groups],
                        r=[[s.reward for s in gp] for gp in groups],
                        **stats,
                    ),
                    allow_nan=False,
                ),
                file=log,
                flush=True,
            )
    assert used == budget == applied + tail
    e.model.save_pretrained(
        path / "adapter", safe_serialization=True, save_embedding_layers=False
    )
    return dict(
        config=cfg,
        seed=e.seed,
        training_tokens=used,
        optimizer_tokens=applied,
        tail_tokens=tail,
        updates=updates,
    )
