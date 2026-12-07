"""Puzzle splits, execution verifier and in-context token boundaries for T2."""

import ast
import itertools
import json
import operator
import random
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
REV = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
PREFIX = "Let us work through the numbers carefully: "
OPEN = ("Step", "First", "Intermediate", "Let", "Calculate")
ARMS = ("4A-1B", "1A-4B", "2A-2B")
OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}
FINAL = re.compile(
    r"\b(?:answer|final(?: answer)?|expression|result|output)(?:\s*:\s*|\s+(?:is|equals)\s+|\s*=\s*)",
    re.IGNORECASE,
)
FROM_VALUE = re.compile(r"(?<![\w.])(-?\d+)\s+from\s+", re.I)
LATEX_MATH = re.compile(r"\\\[(.*?)\\\]|\\\((.*?)\\\)", re.S)
BOXED = re.compile(r"\\boxed\s*\{([^{}]*)\}")
RESULT_CUE = (
    r"(?:\s*=\s*|(?:,\s*|\s+)(?:to\s+(?:reach|get)|giving|gives|yields|for)\b\s*)"
)
WORD_STEP = re.compile(
    r"\b(?:(?:subtract|take)\s+(?P<subtract>-?\d+)\s+from|add\s+(?P<add>-?\d+)\s+(?:to|and)|"
    r"multiply\s+(?P<multiply>-?\d+)\s+by)\s+(?P<base>-?\d+)"
    rf"(?:{RESULT_CUE}|(?:,[ \t]*|[ \t]+)(?=-?\d+[ \t]*(?:[.;,!?\n]|$)))"
    r"(?P<stated>-?\d+)(?!\w|\.\d)",
    re.I,
)
BARE_SUBTRACTION = re.compile(
    r"\b(?:subtract|take)\s+(?P<subtrahend>-?\d+)\s+from\s+(?P<minuend>-?\d+)(?!\w|\.\d)"
    rf"(?P<unparsed_result>{RESULT_CUE})?",
    re.I,
)
# The pilot also uses "then add 11 to reach 275", with the previous result as base.
FOLLOWUP = re.compile(
    r"\b(?P<follow>add|subtract)\s+(?P<amount>-?\d+)\s+to reach\s+(?P<result>-?\d+)(?!\w|\.\d)",
    re.I,
)
CALL = re.compile(r"\b([A-Za-z_]\w*)([ \t]*)\(")
# Narrative cues can introduce a parenthesized expression after a space.
PAREN_CUES = {
    "as",
    "is",
    "with",
    "using",
    "compute",
    "calculate",
    "evaluate",
    "get",
    "gives",
    "use",
    "obtain",
    "yields",
    "expression",
    "return",
}
NUMERIC_X = re.compile(r"(?<=[\d)])[ \t]+[xX][ \t]+(?=[(\d]|-\s*[(\d])")


@dataclass(frozen=True)
class Term:
    value: int
    operands: tuple
    family: int
    # Input multisets obtainable by carrying out subexpressions of this side.
    reductions: frozenset


def expression(text):
    if len(text) > 160 or not re.fullmatch(r"[\d()+*\-\s]+", text):
        raise ValueError("invalid expression")

    def walk(node):
        if (
            isinstance(node, ast.UnaryOp)
            and isinstance(node.op, ast.USub)
            and isinstance(node.operand, ast.Constant)
            and type(node.operand.value) is int
        ):
            v = -node.operand.value
        elif isinstance(node, ast.Constant) and type(node.value) is int:
            v = node.value
        elif isinstance(node, ast.BinOp) and type(node.op) in OPS:
            a, b = walk(node.left), walk(node.right)
            operands = tuple(sorted(a.operands + b.operands))
            if len(operands) > 4:
                raise ValueError("Too many puzzle operands")
            v = OPS[type(node.op)](a.value, b.value)
            reductions = {(v,)} | {
                tuple(sorted(x + y)) for x in a.reductions for y in b.reductions
            }
            return Term(
                v, operands, int(isinstance(node.op, ast.Mult)), frozenset(reductions)
            )
        else:
            raise ValueError("Invalid operation")
        return Term(v, (v,), -1, frozenset({(v,)}))

    return walk(ast.parse(text.strip(), mode="eval").body)


def _word_equation(match):
    base = match["base"]
    if match["subtract"] is not None:
        lhs = f"{base} - {match['subtract']}"
    elif match["add"] is not None:
        lhs = f"{base} + {match['add']}"
    else:
        lhs = f"{base} * {match['multiply']}"
    return f"{lhs} = {match['stated']}"


def _bare_subtraction(match):
    if match["unparsed_result"] is not None:
        raise ValueError("Expected an integer result for the subtraction")
    return f"{match['minuend']} - {match['subtrahend']}"


def _statements(block, bindings, previous, target):
    """Read working in order. Standalone prose numbers are not arithmetic steps."""
    block = re.sub(r"(?m)^[ \t]*\d+[.)][ \t]+", "", block)
    block = WORD_STEP.sub(_word_equation, block)
    block = BARE_SUBTRACTION.sub(_bare_subtraction, block)
    block = FOLLOWUP.sub(
        lambda m: (
            f"apply {'+' if m['follow'].lower() == 'add' else '-'} {m['amount']} to reach {m['result']}"
        ),
        block,
    )

    def boxed_assertion(match):
        payload = match[1].strip()
        if expression(payload).value != target:
            raise ValueError("Boxed answer disagrees with the target")
        # The equality keeps the box's operands in the ordered working, even after prose.
        return f"{target}=({payload})"

    out = []
    for line in re.split(
        r"[\n;]|\.(?=\s|$)|,\s*(?=[^,.;\n]*(?:=|\\boxed\b|\b(?:from|apply|then|next)\b))",
        block,
        flags=re.I,
    ):
        line = line.strip(" \t.`")
        if not line:
            continue
        line = re.sub(r"^(?:step\s+\d+\s*:|then\b)\s*", "", line, flags=re.I)
        apply = re.fullmatch(
            r"(?:and\s+)?apply\s*([+*-])\s*(-?\d+)\s+to reach\s+(-?\d+)", line, re.I
        )
        if apply:
            if previous is None:
                raise ValueError("Missing previous value for apply")
            line = f"{previous}{apply[1]}{apply[2]}={apply[3]}"
        binding = re.fullmatch(r"(?:let\s+)?([A-Za-z])\s*=\s*(.+)", line, re.I)
        if binding:
            line = binding[2]
        line = re.sub(r"\b[A-Za-z]\b", lambda m: str(bindings.get(m[0], m[0])), line)
        if r"\boxed" in line:
            line = BOXED.sub(boxed_assertion, line)
            if r"\boxed" in line:
                raise ValueError("Malformed boxed answer")
        # "N from expr" asserts N = expr. Keep every other equality in the clause.
        verbal = FROM_VALUE.search(line)
        if verbal:
            if "=" not in line[: verbal.start()]:
                line = line[verbal.start() :]
            line = FROM_VALUE.sub(r"\1=", line)
        sides = line.split("=")
        terms = []
        for i, side in enumerate(sides):
            side = side.strip()
            function_call = any(
                not space or word.lower() not in PAREN_CUES
                for word, space in CALL.findall(side)
            )
            if i == 0 and not function_call:
                suffix = re.search(r"[\d.()/^+*\-\s]+$", side)
                if suffix and suffix.start() > 0:
                    lead = side[: suffix.start()]
                    # A prose lead-in can precede arithmetic; an unknown operand cannot.
                    if (
                        not re.fullmatch(r"[A-Za-z][A-Za-z ,:]*", lead)
                        or len(lead.strip()) == 1
                    ):
                        if len(sides) > 1 or binding:
                            raise ValueError("Invalid arithmetic operand")
                        break
                    candidate = suffix[0].strip()
                    if (
                        len(sides) == 1
                        and not binding
                        and not any(c in candidate for c in "+-*")
                    ):
                        break
                    side = candidate
            try:
                terms.append(expression(side))
            except (SyntaxError, ValueError):
                if len(sides) > 1 or binding or function_call:
                    raise ValueError("Invalid arithmetic assertion") from None
                break
        else:
            if len({t.value for t in terms}) != 1:
                raise ValueError("False equality")
            previous = terms[0].value
            if binding:
                bindings[binding[1]] = previous
            out.append((terms, bool(binding)))
    return out, previous


def _consume(statements, original, target):
    pool = list(original)
    family = -1
    pool_history = {tuple(sorted(original))}
    for terms, binding in statements:
        value = terms[0].value
        operations = [t for t in terms if t.family >= 0]
        if not operations:
            if not (binding and value in pool) and pool != [value]:
                return False, family
            continue
        for t in operations:
            rest = pool.copy()
            if (
                t.operands == tuple(sorted(original))
                and pool_history <= t.reductions
                and (len(pool) > 1 or t.family == family)
            ):
                rest = []  # The expanded result may restate partial or complete verified working.
            else:
                try:
                    for i in t.operands:
                        rest.remove(i)
                except ValueError:
                    continue
            # Rewrites can use the same inputs or legitimate intermediate results.
            if not all(other.operands in t.reductions for other in terms):
                continue
            pool = rest + [value]
            pool_history.add(tuple(sorted(pool)))
            family = t.family
            break
        else:
            return False, operations[0].family
    return pool == [target] and family >= 0, family


def verify(text, row):
    """Validate every submitted equality before scoring its executed outer operation."""
    for src, dst in (
        ("×", "*"),
        ("−", "-"),
        ("–", "-"),
        ("\\times", "*"),
        ("\\cdot", "*"),
        ("\\left", ""),
        ("\\right", ""),
        ("$", ""),
    ):
        text = text.replace(src, dst)
    if "\\" in text:
        text = LATEX_MATH.sub(r"\1\2", text)
    text = NUMERIC_X.sub(" * ", text)
    blocks = FINAL.split(text.removeprefix(PREFIX))
    try:
        statements = []
        bindings = {}
        previous = None
        for block in blocks:
            terms, previous = _statements(block, bindings, previous, row["target"])
            statements.extend(terms)
        if not terms:
            return 0, -1
        final_terms = terms[-1][0]
        if final_terms[0].value != row["target"]:
            return 0, next((t.family for t in final_terms if t.family >= 0), -1)
        ok, m = _consume(statements, row["nums"], row["target"])
        return int(ok), m
    except (SyntaxError, ValueError):
        return 0, -1


def build_controlled():
    pilot = json.loads((ROOT / "controlled_721.json").read_text())
    old = {tuple(sorted(r["nums"])): r for r in pilot}
    expanded = generate_controlled(100)
    by_nums = {tuple(sorted(r["nums"])): r for r in expanded}
    assert len(old) == 721 and len(by_nums) == 938 and old.keys() <= by_nums.keys()
    new = [r for r in expanded if tuple(sorted(r["nums"])) not in old]
    assert len(new) == 217
    for idx, row in enumerate(new, 721):
        row["id"] = idx
    rng = random.Random(42)
    rng.shuffle(new)
    rng.shuffle(pilot)
    test = new[:128]
    high = new[128:]
    splits = {}
    for name, n, n_high in (("sft", 320, 48), ("dev", 96, 14), ("train", 176, 27)):
        take = n - n_high
        rows = pilot[:take] + high[:n_high]
        pilot = pilot[take:]
        high = high[n_high:]
        rng.shuffle(rows)
        splits[name] = rows
    assert not high
    return {**splits, "test": test, "reserve": pilot}


@lru_cache(maxsize=1)
def controlled():
    data = build_controlled()
    ids = {k: [r["id"] for r in v] for k, v in data.items()}
    if ids != json.loads((ROOT / "controlled_split.json").read_text()):
        raise ValueError("Controlled enumeration differs from the amended frozen split")
    return data


def style(arm, m, i, singleton):
    others = [j for j in range(5) if j != singleton]
    if arm == "2A-2B":
        return others[(0 if m == "A" else 2) + (i % 2)]
    return others[i % 4] if (arm == "4A-1B") == (m == "A") else singleton


def trace(row, m, j, depth):
    a, op, b, u, outer, c = row[m]
    t = row["target"]
    headers = [
        f"Step 1: {a} {op} {b} = {u}. Step 2: {u} {outer} {c} = {t}. Answer: ",
        f"First, compute {a} {op} {b} = {u}. Next, compute {u} {outer} {c} = {t}. Final: ",
        f"Intermediate: {u} from {a} {op} {b}. Target: {t} from {u} {outer} {c}. Expression: ",
        f"Let u = {a} {op} {b} = {u}, then u {outer} {c} = {t}. Result: ",
        f"Calculate {a} {op} {b} = {u}; apply {outer} {c} to reach {t}. Output: ",
    ]
    return (
        (PREFIX + " " if depth == "delayed" else "")
        + headers[j]
        + f"(({a}{op}{b}){outer}{c})"
    )


def question(row):
    instruction = (
        "Show two steps and the final parenthesized expression."
        if "A" in row
        else "Show brief steps and end with Answer: <expression>."
    )
    return f"Numbers: {row['nums']}. Target: {row['target']}. Use each number once with +, -, * to reach the target. {instruction}"


@dataclass(frozen=True)
class Boundary:
    chat: tuple
    prefix: tuple
    openings: tuple

    def branch(self, y):
        n = len(self.prefix)
        return n if len(y) > n and tuple(y[:n]) == self.prefix else -1


def boundary(tok, row, depth):
    chat = tok.apply_chat_template(
        [{"role": "user", "content": question(row)}],
        tokenize=False,
        add_generation_prompt=True,
    )
    enc = lambda text: tuple(tok.encode(text, add_special_tokens=False))
    base = enc(chat)
    seq = [enc(chat + trace(row, "A", j, depth)) for j in range(5)]
    assert all(s[: len(base)] == base for s in seq)
    prefix = []
    for v in zip(*(s[len(base) :] for s in seq)):
        if len(set(v)) > 1:
            break
        prefix.append(v[0])
    opening = tuple(s[len(base) + len(prefix)] for s in seq)
    assert enc(chat + (PREFIX if depth == "delayed" else "")) == base + tuple(prefix)
    assert tok.decode(prefix, clean_up_tokenization_spaces=False) == (
        PREFIX if depth == "delayed" else ""
    )
    assert len(set(opening)) == 5
    for j, a in enumerate(opening):
        literal = (PREFIX + " " if depth == "delayed" else "") + OPEN[j]
        assert tok.decode(prefix + [a], clean_up_tokenization_spaces=False) == literal
        for m in "AB":
            full = enc(chat + trace(row, m, j, depth))
            assert full[: len(base) + len(prefix) + 1] == base + tuple(prefix) + (a,)
    return Boundary(base, tuple(prefix), opening)


def checked(rows):
    assert len({tuple(sorted(r["nums"])) for r in rows}) == len(rows)
    for r in rows:
        assert min(r["nums"]) >= 2
        for m in "AB":
            expr = (
                r.get(m + "_expr") or trace(r, m, 0, "immediate").split("Answer: ")[-1]
            )
            assert verify("Answer: " + expr, r) == (1, int(m == "B"))
    return rows


NATURAL_CAP = 160
NATURAL_BUDGET = 16 * 8 * NATURAL_CAP * 8
NATURAL_POOL_SIZE = 1158


@lru_cache(maxsize=None)
def natural_moves(a, b):
    return tuple(
        (op, v)
        for op, v in (("+", a + b), ("-", a - b), ("*", a * b))
        if 0 < v <= 60 and (op != "*" or min(a, b) >= 2)
    )


def natural_targets(nums):
    witnesses = {}
    excluded = sum(nums)

    def record(left, right, u, v):
        for op, target in natural_moves(u, v):
            if target < 10 or target == excluded:
                continue
            family = "B" if op == "*" else "A"
            pair = witnesses.setdefault(target, {})
            if family not in pair:
                pair[family] = f"({left}{op}{right})"

    for a, b, c, d in itertools.permutations(nums):
        for op, u in natural_moves(a, b):
            left = f"({a}{op}{b})"
            for second, v in natural_moves(c, d):
                record(left, f"({c}{second}{d})", u, v)
            for second, v in natural_moves(u, c):
                record(f"({left}{second}{c})", d, v, d)
    return [(t, witnesses[t]) for t in sorted(witnesses) if len(witnesses[t]) == 2]


@lru_cache(maxsize=1)
def natural():
    eligible = []
    for nums in itertools.combinations(range(2, 17), 4):
        targets = natural_targets(nums)
        if targets:
            eligible.append((nums, targets))
    assert len(eligible) == NATURAL_POOL_SIZE
    rng = random.Random(42)
    rng.shuffle(eligible)
    rows = []
    for i, (nums, targets) in enumerate(eligible[:1056]):
        target, pair = rng.choice(targets)
        rows.append(
            {
                "id": 10000 + i,
                "nums": list(nums),
                "target": target,
                "A_expr": pair["A"],
                "B_expr": pair["B"],
            }
        )
    return {
        "dev": rows[:128],
        "train": rows[128:768],
        "test": rows[768:1024],
        "reserve": rows[1024:],
    }


def check_data(tok=None):
    c = controlled()
    n = natural()
    crows = list(itertools.chain.from_iterable(c.values()))
    nrows = list(itertools.chain.from_iterable(n.values()))
    checked(crows)
    checked(nrows)
    assert json.loads(json.dumps(generate_controlled())) == json.loads(
        (ROOT / "controlled_721.json").read_text()
    )
    assert len(crows) == 938
    assert {tuple(r["nums"]) for r in crows}.isdisjoint(tuple(r["nums"]) for r in nrows)
    assert {r["id"] for r in crows}.isdisjoint(r["id"] for r in nrows)
    report = {
        k: {s: len(v) for s, v in x.items()}
        for k, x in [("controlled", c), ("natural", n)]
    }
    report["natural_witnesses_verified"] = 2 * len(nrows)
    report["natural_eligible_tuples"] = NATURAL_POOL_SIZE
    report["controlled_total"] = len(crows)
    old = {
        tuple(sorted(r["nums"]))
        for r in json.loads((ROOT / "controlled_721.json").read_text())
    }
    overlap = len(old & {tuple(sorted(r["nums"])) for r in c["test"]})
    if overlap:
        raise ValueError("Pilot-exposed controlled test puzzle")
    report["pilot_test_tuple_overlap"] = overlap
    report["new_triples_by_split"] = {
        k: sum(tuple(sorted(r["nums"])) not in old for r in rows)
        for k, rows in c.items()
    }
    if tok is not None:
        report["boundaries"] = {}
        for depth in ("immediate", "delayed"):
            b = boundary(tok, c["sft"][0], depth)
            for r in crows:
                other = boundary(tok, r, depth)
                assert (other.prefix, other.openings) == (b.prefix, b.openings)
            report["boundaries"][depth] = {
                "prefix": b.prefix,
                "b": len(b.prefix) + 1,
                "openings": b.openings,
            }
    return report


SEEDS = tuple(range(101, 106))


def matrix():
    return [
        (s, depth, arm, method)
        for s in SEEDS
        for depth in ("immediate", "delayed")
        for arm in ARMS[:2]
        for method in ("vanilla", "selected")
    ] + [(s, "immediate", ARMS[2], "vanilla") for s in SEEDS]


def calc(a, op, b):
    return a + b if op == "+" else a - b if op == "-" else a * b


def generate_controlled(stop=75):
    triples = list(itertools.combinations(range(2, stop), 3))
    random.Random(42).shuffle(triples)
    results = []
    for nums in triples:
        plans = {}
        for a, b, c in itertools.permutations(nums):
            for op in "+-*":
                u = calc(a, op, b)
                if u <= 0:
                    continue
                for outer in "+-*":
                    t = calc(u, outer, c)
                    if not 0 < t <= 1000 or t == sum(nums):
                        continue
                    pair = plans.setdefault(t, {})
                    pair.setdefault(
                        "B" if outer == "*" else "A", (a, op, b, u, outer, c)
                    )
        valid = [(t, p) for t, p in plans.items() if len(p) == 2]
        if valid:
            t, p = valid[0]
            results.append(dict(id=len(results), nums=list(nums), target=t, **p))
    return results


if __name__ == "__main__":
    import argparse

    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-data", action="store_true", required=True)
    parser.parse_args()
    print(
        json.dumps(
            check_data(
                AutoTokenizer.from_pretrained(ROOT / "tokenizer", local_files_only=True)
            )
        )
    )
