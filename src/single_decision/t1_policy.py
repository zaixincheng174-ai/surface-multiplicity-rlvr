"""Pinned Qwen LoRA readout, common calibration and measured probe objectives."""

import argparse
import json
import signal
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from t1_data import MASS, Layout, layout

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
OPTIMIZERS = ("lora_sgd", "lora_adamw")
G = 8


def cli(description):
    parser = argparse.ArgumentParser(description=description)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--check-data", action="store_true", help="validate the frozen CPU dataset"
    )
    modes.add_argument(
        "--sanity", action="store_true", help="reduced GPU path, 120-second deadline"
    )
    parser.add_argument("--output", type=Path, default=Path("results"))
    return parser.parse_args()


@contextmanager
def deadline(sanity):
    if not sanity:
        yield
        return

    def expired(*args):
        raise TimeoutError("120-second smoke deadline exceeded")

    previous = signal.signal(signal.SIGALRM, expired)
    signal.alarm(120)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


def save(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


class Run:
    def __init__(self, output, name, sanity):
        self.path = output / (name + ("_sanity" if sanity else ""))
        self.path.mkdir(parents=True, exist_ok=False)
        self.log = self.path / "events.jsonl"
        save(
            self.path / "protocol.json",
            {
                "model": MODEL,
                "revision": REV,
                "lora_rank": 16,
                "lora_alpha": 32,
                "lora_dropout": 0,
                "targets": TARGETS,
                "rollout_group": G,
                "physical_batch": 16,
                "seed": 42,
                "smoke": sanity,
                "production_protocol": True,
            },
        )

    def record(self, kind, **items):
        with self.log.open("a") as f:
            f.write(json.dumps(dict(event=kind, **items), allow_nan=False) + "\n")


class Policy:
    def __init__(self, model, tokenize, token_ids, device):
        self.model = model.eval()
        self.tokenize = tokenize
        self.token_ids = token_ids
        self.device = device
        self.named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
        self.params = [p for _, p in self.named]
        self.initial = [p.detach().cpu().clone() for p in self.params]

    @torch.no_grad()
    def reset(self):
        for p, x in zip(self.params, self.initial):
            p.copy_(x)

    def hidden(self, inputs):
        base = self.model.get_base_model()
        out = base.model(
            input_ids=inputs, attention_mask=(inputs != self.pad), use_cache=False
        )
        lengths = (inputs != self.pad).sum(1)
        last = out.last_hidden_state[
            torch.arange(len(inputs), device=inputs.device), lengths - 1
        ]
        return last.float()


def qwen_encoders(tok):
    def tokenize(text):
        chat = tok.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return tok.encode(chat + "Answer:", add_special_tokens=False)

    def token_ids(letters):
        ids = []
        chat = (
            tok.apply_chat_template(
                [{"role": "user", "content": "Select a tag."}],
                tokenize=False,
                add_generation_prompt=True,
            )
            + "Answer:"
        )
        prefix = tok.encode(chat, add_special_tokens=False)
        for c in letters:
            whole = tok.encode(chat + " " + c, add_special_tokens=False)
            if whole[:-1] != prefix:
                raise ValueError(
                    f"{c} does not append exactly one token at the scoring boundary"
                )
            ids.append(whole[-1])
        assert len(set(ids)) == len(letters)
        return ids

    return tokenize, token_ids


def load_policy(dtype):
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not torch.cuda.is_available():
        raise RuntimeError(
            "GPU mode requires CUDA; use --check-data for CPU validation"
        )
    torch.manual_seed(42)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False
    tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, local_files_only=True)
    base = AutoModelForCausalLM.from_pretrained(
        MODEL,
        revision=REV,
        local_files_only=True,
        torch_dtype=dtype,
        attn_implementation="sdpa",
    ).to("cuda")
    base.config.use_cache = False
    model = get_peft_model(
        base,
        LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0,
            target_modules=TARGETS,
            task_type="CAUSAL_LM",
        ),
    )
    tokenize, token_ids = qwen_encoders(tok)
    policy = Policy(model, tokenize, token_ids, torch.device("cuda"))
    policy.pad = tok.pad_token_id
    return policy


def chunks(indices, n=16):
    for start in range(0, len(indices), n):
        yield indices[start : start + n]


class Benchmark:
    @torch.no_grad()
    def __init__(self, policy, data, *, probes=None):
        self.policy = policy
        self.data = data
        self.probes = data.probes if probes is None else probes
        self.groups = torch.as_tensor(data.groups, device=policy.device)
        seq = [policy.tokenize(t) for t in data.texts]
        width = (
            max(map(len, seq)) + 1
        )  # Keep the same nonempty padding mask for every physical batch.
        self.tokens = torch.tensor(
            [s + [policy.pad] * (width - len(s)) for s in seq], device=policy.device
        )
        base = policy.model.get_base_model()
        self.weight = (
            base.lm_head.weight[policy.token_ids(data.letters)].detach().float()
        )
        idx = np.arange(len(seq))
        self.features = torch.cat([self.hidden(b).detach() for b in chunks(idx)])
        raw = torch.cat(
            [self.head_logits(b, self.weight).detach() for b in chunks(idx)]
        )
        self.raw = raw
        counts = F.one_hot(self.groups, num_classes=3).sum(1)
        target = raw.new_tensor(MASS)[self.groups] / counts.gather(1, self.groups)
        self.target = target
        self.bias = target.log() - raw
        self.max_error = 0.0
        # Replay the calibrated policy independently, including the logical training batch size.
        size = 9 if data.block == 9 else 12
        for ix in [*chunks(np.arange(data.ntrain), size), *chunks(data.probes)]:
            self.certify(self.logits(ix).detach(), ix)

    def indices(self, ix):
        if not 0 < len(ix) <= 16:
            raise ValueError("Physical readout supports 1..16 rows")
        return torch.as_tensor(
            np.pad(ix, (0, 16 - len(ix)), mode="edge"), device=self.policy.device
        )

    def hidden(self, ix):
        return self.policy.hidden(self.tokens[self.indices(ix)])[: len(ix)]

    def head_logits(self, ix, w):
        return F.linear(self.features[self.indices(ix)], w)[: len(ix)]

    def logits(self, ix):
        # Keep the physical shape also for the final matrix multiplication.
        h = self.policy.hidden(self.tokens[self.indices(ix)])
        return F.linear(h, self.weight)[: len(ix)] + self.bias[ix]

    def certify(self, z, ix):
        p = z.detach().softmax(1)
        error = (p - self.target[ix]).abs().max()
        masses = torch.stack([(p * (self.groups[ix] == g)).sum(1) for g in range(3)], 1)
        err = max(
            error.item(),
            (masses - p.new_tensor(MASS)).abs().max().item(),
            (masses[:, 0] - masses[:, 1]).abs().max().item(),
        )
        if not (err < 1e-5):
            raise ValueError(f"Step-zero calibration error {err}")
        self.max_error = max(self.max_error, err)

    def prior_gap(self):
        groups = self.groups[self.probes]
        multi = 0 if (groups[0] == 0).sum().item() == 4 else 1

        def mean(g):
            mask = groups == g
            return ((self.raw[self.probes] * mask).sum(1) / mask.sum(1)).double().mean()

        return (mean(1 - multi) - mean(multi)).item()

    def probe(self, gradient=False, readout=None):
        readout = self.logits if readout is None else readout
        total = correct = 0.0
        gradients = (
            [torch.zeros_like(p) for p in self.policy.params] if gradient else None
        )
        with torch.set_grad_enabled(gradient):
            for ix in chunks(self.probes):
                z = readout(ix)
                g = self.groups[ix]
                # Double reduction keeps small differences in the FP32 step-halving experiment measurable.
                z64 = z.double()
                a = z64.masked_fill(g != 0, -torch.inf).logsumexp(1)
                b = z64.masked_fill(g != 1, -torch.inf).logsumexp(1)
                value = (a - b).sum() / len(self.probes)
                total += value.detach().item()
                correct += (z64.detach().softmax(1) * (g != 2)).sum().item() / len(
                    self.probes
                )
                if gradient:
                    for acc, d in zip(
                        gradients, torch.autograd.grad(value, self.policy.params)
                    ):
                        acc.add_(d.detach())
        return total, correct, gradients


def make_optimizer(params, name):
    if name == "lora_sgd":
        return torch.optim.SGD(params, lr=1e-3)
    if name == "lora_adamw":
        return torch.optim.AdamW(
            params,
            lr=1e-5,
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=0.01,
            foreach=False,
        )
    raise ValueError(name)


def samples(z, uniforms):
    cdf = z.detach().double().softmax(1).cumsum(1)
    cdf[:, -1] = 1.0
    u = torch.as_tensor(uniforms, device=z.device, dtype=torch.float64)
    return torch.searchsorted(cdf.contiguous(), u.contiguous(), right=True)


def objective(z, groups, actions=None):
    valid = groups != 2
    if actions is None:
        return ((G - 1) / G) * (z.softmax(1) * valid).sum(1).mean()
    rw = valid.gather(1, actions).float()
    return (
        (rw - rw.mean(1, keepdim=True)) * z.log_softmax(1).gather(1, actions)
    ).mean()


def train_gradient(bench, ix, uniforms, step, exact=False, audit=None):
    z = bench.logits(ix)
    if step == 0:
        bench.certify(z, ix)
    actions = None if exact else samples(z, uniforms)
    if audit is not None:
        audit.update(
            batch_ids=[bench.data.ids[i] for i in ix],
            actions=actions.tolist(),
            rewards=(bench.groups[ix].gather(1, actions) != 2).int().tolist(),
        )
    loss = -objective(z, bench.groups[ix], actions)
    return torch.autograd.grad(loss, bench.policy.params)


def apply_step(opt, params, grads):
    opt.zero_grad(set_to_none=True)
    for p, g in zip(params, grads):
        p.grad = g
    opt.step()
    opt.zero_grad(set_to_none=True)


@torch.no_grad()
def probabilities(bench, readout=None):
    readout = bench.logits if readout is None else readout
    parts = [readout(ix).detach().double().softmax(1) for ix in chunks(bench.probes)]
    p = torch.cat(parts)
    g = bench.groups[bench.probes]
    q = torch.stack([(p * (g == i)).sum(1) for i in range(3)], 1)
    h = torch.stack(
        [((p * (g == i)) / q[:, i, None]).square().sum(1) for i in range(3)], 1
    )
    return {
        "q": q.tolist(),
        "herfindahl": h.tolist(),
        "action_probabilities": p.tolist(),
    }


def odds_from_probs(stats):
    q = np.asarray(stats["q"])
    return float(np.mean(np.log(q[:, 0] / q[:, 1])))


def benchmark(policy, partition, mirror, smoke):
    data = layout(partition, mirror, training_only=smoke)
    if smoke:
        n = 4 * data.block
        ix = np.r_[np.arange(n), np.arange(n, n + 32)]
        data = Layout(
            [data.texts[i] for i in ix],
            data.groups[ix],
            [data.ids[i] for i in ix],
            data.letters,
            n,
            data.block,
        )
    return Benchmark(policy, data)
