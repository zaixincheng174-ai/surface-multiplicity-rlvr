"""Frozen, source-qualified problem IDs and exact final-number rewards."""

import argparse
import io
import json
import re
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent
INPUT = ROOT / "inputs"
GSM = "openai/gsm8k"
SVAMP = "ChilleD/SVAMP"
GSM_REV = "740312add88f781978c0658806c59bc2815b9866"
SVAMP_REV = "5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef"
SPLITS = {
    "rubric_dev": (GSM, "train", 40),
    "dev_select": (GSM, "train", 128),
    "rl_train": (GSM, "train", 640),
    "test_150": (GSM, "test", 150),
    "svamp_150": (SVAMP, "test", 150),
}

DEC = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|\.\d+"
NUMBER = re.compile(rf"[+-]?\s*\$?\s*[+-]?(?:{DEC})(?:\s*/\s*[+-]?(?:{DEC}))?")
MARK = re.compile(
    r"####|\\boxed\s*\{|\b(?:the\s+)?(?:final|corrected|correct)\s+answer(?:\s+(?:is|should\s+be)\b|\s*[:=])"
    r"|(?:\b(?:correction|corrected)|(?:^|(?<=[.!?]))[ \t]*actually)\s*[:,]\s*"
    r"(?:(?:it(?:'s|\s+is|\s+should\s+be)|(?:the\s+)?answer\s+(?:is|should\s+be))\s+)?"
    r"|^[ \t]*actually,?\s+it(?:'s|\s+is|\s+should\s+be)\s+",
    re.I | re.M,
)


def numeric(text):
    clean = re.sub(r"[\s,$]", "", text)
    a, sep, b = clean.partition("/")
    try:
        return Fraction(a) / (Fraction(b) if sep else 1)
    except (ValueError, ZeroDivisionError):
        return None


def _answer_field(part, boxed):
    if boxed:
        if "}" not in part:
            return None
        part = part.split("}", 1)[0]
    part = part.strip().lstrip(":").strip()
    part = re.sub(r"^(\*\*|\*|`)(.+?)\1(?=[\s.,!?;:]|$)", r"\2", part, count=1)
    if not part:
        return None
    m = NUMBER.match(part.splitlines()[0])
    if not m:
        return None
    rest = part.splitlines()[0][m.end() :].strip().removeprefix("$").strip()
    rest = (
        re.sub(r"^(?:%|percent\b)", "", rest, flags=re.I)
        .strip()
        .removeprefix("$")
        .strip()
    )
    if boxed:
        if rest not in ("", "."):
            return None
    else:
        # Units are accepted. A second number, operator, or malformed grouping
        # in the same answer field makes the assertion ambiguous.
        tail = re.split(r"[.!?](?:\s+|$)", rest, maxsplit=1)[0].strip()
        if tail and not re.fullmatch(
            r"[,;:]?\s*(?:[A-Za-z]+(?:[ -][A-Za-z]+)*)?", tail
        ):
            return None
    return numeric(m[0])


def parsed_answer(text):
    """Use the last hash field, then last box, then last explicit final phrase."""
    text = text.replace(r"\$", "$").replace(r"\%", "%")
    for delim in (r"\[", r"\]", r"\(", r"\)"):
        text = text.replace(delim, "")
    text = re.sub(r"\\(?:d?frac)\s*\{(-?\d+)\}\s*\{(-?\d+)\}", r"\1/\2", text)
    text = re.sub(
        r"(?<!\w)(\*{1,3}|_{1,3}|`{1,3})(?=\S)([^\n]+?)(?<=\S)\1(?!\w)", r"\2", text
    )
    marks = list(MARK.finditer(text))
    if not marks:
        return None
    kinds = [
        "hash" if m[0] == "####" else "box" if m[0].startswith("\\") else "phrase"
        for m in marks
    ]
    fields = [
        text[m.end() : marks[i + 1].start() if i + 1 < len(marks) else len(text)]
        for i, m in enumerate(marks)
    ]
    values = [_answer_field(field, kind == "box") for field, kind in zip(fields, kinds)]
    for i in reversed(range(len(marks) - 1)):
        if (kinds[i + 1] == "box" or kinds[i] == "phrase") and not fields[i].strip(
            " \t\n:$*`"
        ):
            values[i] = values[i + 1]
    kind = next(k for k in ("hash", "box", "phrase") if k in kinds)
    last = values[max(i for i, k in enumerate(kinds) if k == kind)]
    seen_answer = False
    for kind, value in zip(kinds, values):
        if value is not None:
            if value != last:
                return None
            seen_answer = True
        elif seen_answer and kind == "phrase":
            return None
    if last is None:
        return None
    return str(last)


def verify(text, gold):
    parsed = parsed_answer(text)
    return parsed, int(parsed is not None and Fraction(parsed) == Fraction(str(gold)))


def prompt(row):
    return (
        "Solve the following math problem step by step. Put your final numeric answer after ####.\n\nProblem: "
        + row["question"]
    )


def manifests():
    gsm = json.loads((INPUT / "gsm8k_splits.json").read_text())
    sv = json.loads((INPUT / "svamp_150_ids.json").read_text())
    assert (gsm["dataset"], gsm["config"], sv["dataset"], sv["split"]) == (
        GSM,
        "main",
        SVAMP,
        "test",
    )
    ids = {}
    seen = set()
    for name, (repo, split, n) in SPLITS.items():
        indices = gsm[name + "_ids"] if repo == GSM else sv["test_150_ids"]
        size = gsm[split + "_split_size"] if repo == GSM else sv["split_size"]
        keys = {(repo, split, i) for i in indices}
        assert len(indices) == len(keys) == n and not keys & seen
        assert all(type(i) is int and 0 <= i < size for i in indices)
        ids[name] = indices
        seen.update(keys)
    return ids


def make_row(repo, split, index, source):
    if repo == GSM:
        question = source["question"].strip()
        gold = numeric(source["answer"].rsplit("####", 1)[1].strip())
    else:
        question = f"{source['Body'].strip()} {source['Question'].strip()}"
        gold = numeric(str(source["Answer"]))
    if not question or gold is None:
        raise ValueError((repo, split, index))
    return dict(
        id=f"{repo}/{split}/{index}", index=index, question=question, gold=str(gold)
    )


def prepare(fetch):
    ids = manifests()
    sources = {
        (GSM, "train"): fetch(GSM, GSM_REV, "main/train-00000-of-00001.parquet"),
        (GSM, "test"): fetch(GSM, GSM_REV, "main/test-00000-of-00001.parquet"),
        (SVAMP, "test"): fetch(SVAMP, SVAMP_REV, "data/test-00000-of-00001.parquet"),
    }
    assert [len(t) for t in sources.values()] == [7473, 1319, 300]
    for name, (repo, split, _) in SPLITS.items():
        path = INPUT / (name + ".jsonl")
        rows = [make_row(repo, split, i, sources[repo, split][i]) for i in ids[name]]
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows))
        tmp.replace(path)


def load(name):
    repo, split, n = SPLITS[name]
    ids = manifests()[name]
    rows = [json.loads(s) for s in (INPUT / (name + ".jsonl")).read_text().splitlines()]
    assert len(rows) == n and [(r["id"], r["index"]) for r in rows] == [
        (f"{repo}/{split}/{i}", i) for i in ids
    ]
    return rows


def check_data():
    seen = set()
    for name in SPLITS:
        rows = load(name)
        questions = {" ".join(r["question"].split()) for r in rows}
        assert questions.isdisjoint(seen), name
        seen.update(questions)
        for r in rows:
            assert Fraction(r["gold"]) == Fraction(parsed_answer("#### " + r["gold"]))
    return {name: n for name, (_, _, n) in SPLITS.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--check-data", action="store_true")
    a = parser.parse_args()
    if a.prepare:
        import requests
        import pyarrow.parquet as pq

        def fetch(repo, rev, path):
            url = f"https://huggingface.co/datasets/{repo}/resolve/{rev}/{path}"
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            return pq.read_table(io.BytesIO(resp.content)).to_pylist()

        prepare(fetch)
    print(json.dumps(check_data()))
