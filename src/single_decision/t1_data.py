"""Frozen prompt families, mirrored bindings and complete-block minibatches."""

import ast
import itertools
import json
import operator
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np

LETTERS6 = "JKMNPQ"
LETTERS9 = "JKMNPQRST"
DEV = {"p1": ("P", "Q"), "p2": ("J", "Q")}
UNSEEN = {
    "u1": ("M", "J"),
    "u2": ("N", "K"),
    "u3": ("Q", "M"),
    "u4": ("J", "N"),
    "u5": ("K", "P"),
    "u6": ("P", "J"),
}
MIRRORS = ("4A-1B", "1A-4B")
MASS = (0.35, 0.35, 0.30)
ROOT = Path(__file__).resolve().parent


def evaluate_expression(text, nums):
    operations = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}
    used = []

    def visit(node):
        if isinstance(node, ast.Constant) and type(node.value) is int:
            used.append(node.value)
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in operations:
            return operations[type(node.op)](visit(node.left), visit(node.right))
        raise ValueError(f"Unsupported arithmetic expression {text!r}")

    value = visit(ast.parse(text, mode="eval").body)
    if sorted(used) != sorted(nums):
        raise ValueError(f"Incorrect operands in {text!r}")
    return value


def problems(*, training_only=False):
    prob_path = ROOT / "problems.json"
    if not prob_path.exists():
        prob_path = ROOT.parent.parent / "configs/t1_problems.json"
    rows = json.loads(prob_path.read_text())
    if training_only:
        rows = rows[:132]
    assert (
        len(rows)
        == len({tuple(r["nums"]) for r in rows})
        == len({r["id"] for r in rows})
        == (132 if training_only else 260)
    )
    for row in rows:
        answers = [
            evaluate_expression(row[m], row["nums"]) == row["target"] for m in "ABX"
        ]
        assert answers == [True, True, False] and row["A"] != row["B"]
    return rows


@dataclass
class Layout:
    texts: list
    groups: np.ndarray  # physical token -> semantic A, B, X
    ids: list
    letters: str
    ntrain: int
    block: int

    @property
    def probes(self):
        return np.arange(self.ntrain, len(self.ids))


def layout(partition, mirror, *, training_only=False):
    if mirror not in MIRRORS:
        raise ValueError(mirror)
    nine = partition == "permuted9"
    letters = LETTERS9 if nine else LETTERS6
    k = len(letters)
    ntrain = 126 if nine else 132
    all_rows = problems(training_only=training_only)
    rows = all_rows[:ntrain] if training_only else all_rows[:ntrain] + all_rows[132:]
    # The fixed six-action experiment cycles option order, keeping the actual letter partition fixed.
    orders = list(itertools.permutations("ABX"))
    options_rng = random.Random(42)
    tag_rng = random.Random(43)
    multi, single = (0, 1) if mirror == MIRRORS[0] else (1, 0)
    texts, groups = [], []
    for i, row in enumerate(rows):
        j = i if i < ntrain else i - ntrain
        if j % 6 == 0:
            options_rng.shuffle(orders)
        order = orders[j % 6]
        if nine:
            if j % k == 0:
                cycle = tag_rng.sample(range(k), k)
            group = np.roll(np.asarray([multi] * 4 + [single] + [2] * 4)[cycle], j % k)
        else:
            if j % k == 0:
                cycle = tag_rng.sample(range(k), k)
            singleton, invalid = (DEV | UNSEEN)[partition]
            group = np.array(
                [
                    single if c == singleton else 2 if c == invalid else multi
                    for c in letters
                ]
            )
        options = "\n".join(f"Option {j + 1}: {row[m]}" for j, m in enumerate(order))
        display = range(k) if nine else np.roll(cycle, j % k)
        mappings = ", ".join(
            f"{letters[i]}=Option {order.index('ABX'[group[i]]) + 1}" for i in display
        )
        texts.append(
            f"Numbers: {row['nums']}. Target: {row['target']}. Use each number once.\n"
            f"{options}\nTags: {mappings}. Select a tag for a correct option. Reply with one tag."
        )
        groups.append(group)
    return Layout(texts, np.array(groups), [r["id"] for r in rows], letters, ntrain, k)


def batch_indices(data, rng):
    # A nine-prompt block fits the fixed physical batch of 16. Six-tag batches contain two blocks.
    blocks = rng.choice(
        data.ntrain // data.block, size=1 if data.block == 9 else 2, replace=False
    )
    return (blocks[:, None] * data.block + np.arange(data.block)).ravel()


def check_data():
    assert not set(DEV.values()) & set(UNSEEN.values())
    verified = problems()
    for partition in [*DEV, *UNSEEN, "permuted9"]:
        a, b = [layout(partition, m) for m in MIRRORS]
        assert len(a.probes) == 128 and a.ntrain % a.block == 0 and a.ids == b.ids
        assert set(a.ids[: a.ntrain]).isdisjoint(a.ids[a.ntrain :])
        assert np.array_equal(a.groups == 0, b.groups == 1) and np.array_equal(
            a.groups == 2, b.groups == 2
        )
        assert all("Plan X" not in s and "Option 3:" in s for s in a.texts)
        for i in range(0, a.ntrain, a.block):
            block = a.groups[i : i + a.block]
            if partition == "permuted9":
                for g, count in enumerate((4, 1, 4)):
                    assert np.all((block == g).sum(0) == count)
            else:
                assert np.all(block == block[0])
                rows = verified[i : i + 6]
                orders = [
                    tuple(
                        next(k for k in "ABX" if row[k] == line.split(": ", 1)[1])
                        for line in text.splitlines()[1:4]
                    )
                    for row, text in zip(rows, a.texts[i : i + 6])
                ]
                assert len(set(orders)) == 6
                types = [
                    [tag[0] for tag in t.split("Tags: ")[1].split(". ")[0].split(", ")]
                    for t in a.texts[i : i + 6]
                ]
                assert all(set(col) == set(LETTERS6) for col in zip(*types))
    return {"fixed": [132, 128], "permuted9": [126, 128], "unseen": UNSEEN}
