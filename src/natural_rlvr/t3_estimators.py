"""Single-update ascent surrogates. Shapes are [prompt, rollout, response position]."""

import torch

ENTROPY_WINDOW = 128
METHODS = ("vanilla", "invpi_mean", "invpi_snis", "raw_branch_loo")


@torch.no_grad()
def stopping_indices(
    entropy, mask, rule, threshold=None, oracle=None, random_depth=None
):
    valid = mask.bool()
    if rule == "entropy":
        candidates = valid & (entropy >= threshold)
        candidates[..., ENTROPY_WINDOW:] = False
        return torch.where(candidates.any(-1), candidates.long().argmax(-1), -1)
    if rule == "token1":
        idx = torch.zeros_like(valid[..., 0], dtype=torch.long)
    elif rule == "oracle":
        idx = oracle
    elif rule == "random":
        idx = random_depth
    else:
        raise ValueError(rule)
    idx = idx.detach().long()
    reached = idx.ge(0) & idx.lt(mask.sum(-1))
    return torch.where(reached, idx, -1)


def threshold_from_maxima(values):
    import statistics

    if not values:
        raise ValueError("No warm entropy observations")
    return float(statistics.median(values))


@torch.no_grad()
def coefficients(rewards, branch_lp, idx, method, tau, permutation=None):
    if method not in METHODS or not 0 < tau <= 1 or rewards.shape[-1] < 2:
        raise ValueError((method, tau))
    r = rewards.detach()
    hit = idx.ge(0)
    advantage = r - r.mean(-1, keepdim=True)
    prob = branch_lp.detach().exp()
    w = torch.where(hit, prob.clamp_min(tau).reciprocal(), 1.0)
    if permutation is not None:
        if not torch.equal(hit, hit.gather(-1, permutation)):
            raise ValueError("Shuffle must preserve hit status")
        w = w.gather(-1, permutation)
    if method == "vanilla":
        coef = advantage
    elif method == "invpi_mean":
        coef = w / w.mean(-1, keepdim=True) * advantage
    elif method == "invpi_snis":
        wr = w * r
        baseline = (wr.sum(-1, keepdim=True) - wr) / (w.sum(-1, keepdim=True) - w)
        coef = w * (r - baseline)
    else:
        # Matched (G-1)/G times plain LOO is algebraically the centered reward.
        coef = advantage
    coef = torch.where(hit, coef, advantage)
    return (
        advantage,
        coef,
        w,
        {
            "hit_rate": hit.float().mean().item(),
            "floor_hit_rate": ((prob < tau) & hit).sum().item()
            / max(1, hit.sum().item()),
            "ess": (w.sum(-1).square() / w.square().sum(-1)).mean().item(),
        },
    )


def loss(
    logp,
    raw,
    mask,
    rewards,
    idx,
    behavior_lp,
    method,
    tau,
    branch_only=False,
    permutation=None,
    score_only=False,
):
    idx = idx.detach().long()
    if not torch.all((idx == -1) | ((idx >= 0) & (idx < mask.sum(-1)))):
        raise ValueError("Index outside sampled response")
    pos = idx.clamp_min(0)[..., None]
    sb = logp.gather(-1, pos).squeeze(-1)
    z = raw.gather(-1, pos).squeeze(-1)
    old = behavior_lp.gather(-1, pos).squeeze(-1)
    a, c, w, diag = coefficients(rewards, old, idx, method, tau, permutation)
    S = (logp * mask).sum(-1)
    if method == "raw_branch_loo":
        # Modify only the branch contribution. No-hit paths use exactly the vanilla expression.
        hit = a * (S - sb + w * z)
    elif branch_only:
        hit = a * (S - sb) + c * sb
    else:
        hit = c * S
    if score_only:
        projected = a * w * z if method == "raw_branch_loo" else c * sb
        return -torch.where(
            idx >= 0, projected, torch.zeros_like(projected)
        ).mean(), diag
    return -torch.where(idx >= 0, hit, a * S).mean(), diag


@torch.no_grad()
def shuffle_hits(idx, generator):
    perm = torch.arange(idx.shape[-1], device=idx.device).expand_as(idx).clone()
    for row, ix in zip(perm, idx):
        h = torch.where(ix >= 0)[0]
        row[h] = h[torch.randperm(len(h), generator=generator).to(h.device)]
    return perm


def baseline_loss(name, coef, logp, mask, rewards, behavior_lp, entropy=None, kl=None):
    S = (logp * mask).sum(-1)
    r = rewards.detach()
    a = r - r.mean(-1, keepdim=True)
    if name in ("grpo_std", "ucpo"):
        a = a / (r.std(-1, keepdim=True) + 1e-6)
    if name == "ucpo":
        # Lochab et al., Eqs. 48–52: redistribute only correct-response advantage mass.
        good = r.bool()
        v = -(behavior_lp.detach() * mask).sum(-1)
        v = v.masked_fill(~good, -torch.inf)
        v = torch.where(good.any(-1, keepdim=True), v, 0.0).softmax(-1)
        a = torch.where(
            good, a * ((1 - coef) + coef * good.sum(-1, keepdim=True) * v), a
        )
    elif name not in ("vanilla", "reft", "kl", "entropy", "grpo_std"):
        raise ValueError(name)
    objective = a * S
    if name == "entropy":
        objective = objective + coef * (entropy * mask).sum(-1)
    if name == "kl":
        objective = objective - coef * (kl * mask).sum(-1)
    return -objective.mean()


def reft_starts(scores, tokenizer, k, n, g, generator):
    if not 0 < k <= n or g % k:
        raise ValueError("Invalid REFT allocation")
    banned = set(tokenizer.all_special_ids)
    valid = []
    for i in scores.detach().argsort(descending=True).tolist():
        if i < len(tokenizer) and i not in banned and tokenizer.decode([i]).strip():
            valid.append(i)
        if len(valid) == n:
            break
    if len(valid) < n:
        raise ValueError("Too few valid REFT openings")
    selected = [valid[j] for j in torch.randperm(n, generator=generator)[:k].tolist()]
    return [i for i in selected for _ in range(g // k)]
