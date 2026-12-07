"""Replay every archived response and independently check simple explicit arithmetic claims."""

import ast
import json
import operator
import re

from t2_data import BARE_SUBTRACTION, FOLLOWUP, ROOT, WORD_STEP, verify

ARCHIVE = ROOT.parent / "pilot_c03_v2" / "partB_eval_samples.jsonl"
# Match complete elementary claims, avoiding a suffix of a longer arithmetic expression.
CLAIM = re.compile(
    r"(?<![\w.+*/()\-])(-?\d+)\s*([+*\-])\s*(-?\d+)\s*=\s*(-?\d+)(?![\d.]\d|\d)"
)


VERBAL = re.compile(
    "|".join(
        (
            WORD_STEP.pattern,
            BARE_SUBTRACTION.pattern,
            FOLLOWUP.pattern,
            r"(?<![\w.])(?P<value>-?\d+)\s+from\s+",
        )
    ),
    re.I,
)
PRECEDING_RESULT = re.compile(
    rf"(?:(?:=|\bto reach|\bto get|\bgiving|\bgives|\byields|\bfor)\s*(?P<explicit>-?\d+)"
    rf"|{BARE_SUBTRACTION.pattern})\s*[.,;]?\s*(?:(?:and|then)\s+)*$",
    re.I,
)
ARITHMETIC = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul}


def normalise(text):
    text = text.replace("×", "*").replace("−", "-").replace("–", "-")
    return re.sub(r"(?<=[\d)])\s+[xX]\s+(?=[(\d-])", " * ", text)


def false_working(text):
    for m in CLAIM.finditer(text):
        prefix = text[: m.start()].rstrip()
        suffix = text[m.end() :].lstrip()
        if prefix.endswith(("+", "-", "*", "/", "(")) or suffix.startswith(
            ("+", "-", "*", "/", "=")
        ):
            continue
        a, op, b, c = m.groups()
        if {"+": operator.add, "-": operator.sub, "*": operator.mul}[op](
            int(a), int(b)
        ) != int(c):
            return True
    return False


def verbal_value(node):
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
        return -verbal_value(node.operand)
    if isinstance(node, ast.BinOp) and type(node.op) in ARITHMETIC:
        return ARITHMETIC[type(node.op)](
            verbal_value(node.left), verbal_value(node.right)
        )
    raise ValueError("Unsupported verbal expression")


def verbal_claims(text):
    """Independently score the numeric RHS, tracking unsupported claims explicitly."""
    for match in VERBAL.finditer(text):
        if match["minuend"] is not None:
            if match["unparsed_result"] is not None:
                yield None
            continue  # An instruction to subtract contains no asserted result.
        if match["follow"] is not None:
            prior = PRECEDING_RESULT.search(text[: match.start()])
            if prior is None or prior["unparsed_result"] is not None:
                yield None
            else:
                base = (
                    int(prior["explicit"])
                    if prior["explicit"] is not None
                    else int(prior["minuend"]) - int(prior["subtrahend"])
                )
                amount = int(match["amount"])
                value = (
                    base + amount if match["follow"].lower() == "add" else base - amount
                )
                yield value == int(match["result"])
            continue
        if match["stated"] is not None:
            base = int(match["base"])
            if match["subtract"] is not None:
                value = base - int(match["subtract"])
            elif match["add"] is not None:
                value = base + int(match["add"])
            else:
                value = base * int(match["multiply"])
            yield value == int(match["stated"])
            continue
        rhs = re.split(
            r"[=,;.?!\n]|\s+(?:from|to reach|target)\b",
            text[match.end() :],
            maxsplit=1,
            flags=re.I,
        )[0]
        try:
            value = verbal_value(ast.parse(rhs.strip(), mode="eval").body)
        except (SyntaxError, ValueError):
            yield None
        else:
            yield value == int(match["value"])


BOX_WRAPPERS = {
    "bare": ("", ""),
    "therefore": ("Therefore, ", ""),
    "display_brackets": (r"\[", r"\]"),
    "inline_parentheses": (r"\(", r"\)"),
    "display_dollars": ("$$", "$$"),
    "inline_dollars": ("$", "$"),
    "therefore_display": (r"Therefore, \[", r"\]"),
}


def scan(path=ARCHIVE):
    puzzles = json.loads((ROOT / "controlled_721.json").read_text())
    counts = dict(
        samples=0,
        positives=0,
        explicit_false_working=0,
        verbal_claims=0,
        unsupported_verbal_claims=0,
        unsupported_verbal_positives=0,
        verbal_false_working=0,
        verbal_false_positives=0,
        false_working_positives=0,
        correct_boxed_copy_rewards=dict.fromkeys(BOX_WRAPPERS, 0),
        wrong_boxed_copy_rewards=dict.fromkeys(BOX_WRAPPERS, 0),
    )
    with path.open() as stream:
        for line in stream:
            item = json.loads(line)
            puzzle = puzzles[item["id"]]
            reward, _ = verify(item["text"], puzzle)
            if reward:
                correct_box = r"\boxed{" + str(puzzle["target"]) + "}"
                wrong_box = r"\boxed{" + str(puzzle["target"] + 1) + "}"
                for label, (opening, closing) in BOX_WRAPPERS.items():
                    prefix = item["text"] + "\n" + opening
                    counts["correct_boxed_copy_rewards"][label] += verify(
                        prefix + correct_box + closing, puzzle
                    )[0]
                    counts["wrong_boxed_copy_rewards"][label] += verify(
                        prefix + wrong_box + closing, puzzle
                    )[0]
            text = normalise(item["text"])
            false = false_working(text)
            verbal = list(verbal_claims(text))
            bad = False in verbal
            counts["verbal_claims"] += len(verbal)
            counts["unsupported_verbal_claims"] += verbal.count(None)
            counts["unsupported_verbal_positives"] += int(None in verbal and reward)
            counts["verbal_false_working"] += int(bad)
            counts["verbal_false_positives"] += int(bad and reward)
            counts["samples"] += 1
            counts["positives"] += reward
            counts["explicit_false_working"] += int(false)
            counts["false_working_positives"] += int((false or bad) and reward)
    return counts


if __name__ == "__main__":
    counts = scan()
    print(json.dumps(counts))
    assert counts["samples"] == 41984
    assert counts["positives"] > 0
    assert all(
        n == counts["positives"] for n in counts["correct_boxed_copy_rewards"].values()
    )
    assert not any(counts["wrong_boxed_copy_rewards"].values())
    assert counts["verbal_false_working"] > 0
    assert (
        counts["false_working_positives"] == counts["unsupported_verbal_positives"] == 0
    )
