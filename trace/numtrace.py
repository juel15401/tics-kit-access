"""Trace every number in a manuscript back to the code that produced it.

Three independent checks, each reported separately:

1. INTERNAL ARITHMETIC -- claims the manuscript makes about its own numbers.
   "117 of 222 (52.7%)" asserts 117/222 == 0.527. "n = 24 storms" in the abstract and
   "twenty-three boosted trees" in the results assert two different counts of one thing.
   These need no code and no data: the manuscript either agrees with itself or it does not.

2. TRACEABILITY -- does each number appear in the analysis output?
   Reads the machine-readable artefacts the pipeline writes (facts.json, *.csv) and asks,
   for each number in the text, whether some value in those artefacts rounds to it.

3. MISMATCH -- a number that is close to a code output but not equal to it under any
   rounding rule. These are the dangerous ones: a stale figure left behind by a rerun.

Design notes
------------
"Untraceable" is not "wrong". A manuscript legitimately contains numbers that no script
produced: sample sizes quoted from a cited paper, dates, grant numbers, equipment model
numbers, page references. The report separates these out rather than crying wolf, and
`--annotate` writes a side-by-side file so an author can mark each one.

Rounding is matched generously and the rule that matched is always named, so a reader can
tell "agrees to 1 dp" from "agrees only after rounding to the nearest integer".

Usage:
  python -I trace/numtrace.py --text manuscript.txt --facts out/facts.json out/kit_nb.csv
  python -I trace/numtrace.py --text ms.txt --facts f.json --report trace_report.md --json trace.json
"""
from __future__ import annotations

import argparse
import csv
import dataclasses
import json
import math
import pathlib
import re
import sys
from typing import Any, Iterable

# ---------------------------------------------------------------------------- numbers

# A number, optionally signed, with thousands separators and/or a decimal part,
# optionally in scientific notation, optionally followed by a percent sign.
NUM_RE = re.compile(
    r"""(?<![\w.])            # not mid-word and not a second dot (so 1.2.3 is skipped)
        # A hyphen directly after a digit is a range separator ("1.26-1.38"), not a minus,
        # so it is not read as a sign. A Unicode minus always is one.
        (?P<sign>(?<![\d])-|\u2212)?
        (?P<body>\d{1,3}(?:,\d{3})+(?:\.\d+)?   # 1,234 or 1,234.5
                |\d+\.\d+                        # 12.34
                |\d+)                            # 12
        (?:\s*(?:[eE]|\u00d7\s*10\^?)\s*(?P<exp>[-\u2212+]?\d+))?   # 1e-5, 1 x 10^-15
        (?P<pct>\s*%)?
        (?![\w])              # not followed by a letter (skips 5G, 2nd, R2 handled below)
    """,
    re.VERBOSE,
)

WORD_NUMBERS = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
    "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13,
    "fourteen": 14, "fifteen": 15, "sixteen": 16, "seventeen": 17, "eighteen": 18,
    "nineteen": 19, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60,
    "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100, "thousand": 1000,
}
# Compound written numbers up to "ninety-nine", plus "twenty-four" style hyphenation.
WORD_RE = re.compile(
    r"\b(?P<w>(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)[-\s](?:one|two|three|four|five|six|seven|eight|nine)"
    r"|zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|thirteen|fourteen|fifteen"
    r"|sixteen|seventeen|eighteen|nineteen|twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)\b",
    re.IGNORECASE,
)

# Numbers that are almost never analysis output. Matched on the text around the number.
NOT_A_RESULT = re.compile(
    r"""(?:^|[\s(\[])                     # start of a token
        (?: 19\d\d | 20\d\d )             # a year
        (?:$|[\s).,;\]])""",
    re.VERBOSE,
)
CITATION_CTX = re.compile(
    r"(?:19|20)\d\d[a-z]?\s*\)|et\sal\.|doi|DOI|https?://|ISBN|p\.\s*\d|pp\.\s*\d"
    r"|R\s*(?:Core\s*Team|version)|v?\d+\.\d+\.\d+|grant|Grant|award|NCT\d|GenBank|accession",
)
UNIT_CTX = re.compile(
    r"\b(?:CI|confidence\s+interval|IQR|SD|SE|P|p)\s*[=<>\u2264\u2265]|95\s*%|\bn\s*=",
)


@dataclasses.dataclass
class Num:
    value: float
    raw: str
    start: int
    end: int
    is_pct: bool
    context: str
    section: str = ""

    @property
    def decimals(self) -> int:
        body = self.raw.replace(",", "").rstrip("%").strip()
        return len(body.split(".")[1]) if "." in body else 0


def _section_of(text: str, pos: int) -> str:
    """Nearest preceding heading-like line, for grouping the report."""
    head = ""
    for m in re.finditer(r"(?m)^\s{0,3}(?:#{1,6}\s*)?([A-Z][A-Za-z0-9 ,'\u2013-]{2,60})\s*$", text[:pos]):
        head = m.group(1).strip()
    return head


def extract_numbers(text: str, include_words: bool = True) -> list[Num]:
    """Every number in the text, with 90 characters of surrounding context."""
    out: list[Num] = []
    for m in NUM_RE.finditer(text):
        body = m.group("body").replace(",", "")
        try:
            v = float(body)
        except ValueError:
            continue
        if m.group("sign"):
            v = -v
        if m.group("exp"):
            v *= 10 ** float(m.group("exp").replace("\u2212", "-"))
        lo, hi = max(0, m.start() - 90), min(len(text), m.end() + 90)
        out.append(Num(v, m.group(0).strip(), m.start(), m.end(), bool(m.group("pct")),
                       " ".join(text[lo:hi].split()), _section_of(text, m.start())))
    if include_words:
        for m in WORD_RE.finditer(text):
            w = m.group("w").lower().replace("\u2013", "-")
            if "-" in w or " " in w:
                a, b = re.split(r"[-\s]", w, maxsplit=1)
                v = WORD_NUMBERS[a] + WORD_NUMBERS[b]
            else:
                v = WORD_NUMBERS[w]
            lo, hi = max(0, m.start() - 90), min(len(text), m.end() + 90)
            out.append(Num(float(v), m.group(0), m.start(), m.end(), False,
                           " ".join(text[lo:hi].split()), _section_of(text, m.start())))
    return sorted(out, key=lambda n: n.start)


# ---------------------------------------------------------------------------- facts

def load_facts(paths: Iterable[str]) -> list[dict]:
    """Flatten every analysis artefact into [{value, path, source}] records."""
    recs: list[dict] = []
    for p in paths:
        path = pathlib.Path(p)
        if not path.exists():
            print(f"warning: no such facts file: {p}", file=sys.stderr)
            continue
        if path.suffix == ".json":
            _walk(json.loads(path.read_text()), path.name, "", recs)
        elif path.suffix in {".csv", ".tsv"}:
            delim = "\t" if path.suffix == ".tsv" else ","
            with path.open(newline="") as fh:
                for i, row in enumerate(csv.DictReader(fh, delimiter=delim)):
                    label = row.get("model") or row.get("term") or row.get("kernel") or row.get("region") or str(i)
                    for k, raw in row.items():
                        if raw is None or k is None:
                            continue
                        try:
                            recs.append({"value": float(str(raw).replace(",", "")),
                                         "path": f"{label}.{k}", "source": path.name})
                        except ValueError:
                            continue
        else:
            print(f"warning: unsupported facts file type: {p}", file=sys.stderr)
    return recs


def _walk(node: Any, source: str, prefix: str, out: list[dict]) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            _walk(v, source, f"{prefix}.{k}" if prefix else str(k), out)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _walk(v, source, f"{prefix}[{i}]", out)
    elif isinstance(node, bool):
        return
    elif isinstance(node, (int, float)) and math.isfinite(node):
        out.append({"value": float(node), "path": prefix, "source": source})
    elif isinstance(node, str):
        for m in NUM_RE.finditer(node):
            try:
                out.append({"value": float(m.group("body").replace(",", "")),
                            "path": f"{prefix}(text)", "source": source})
            except ValueError:
                continue


# ---------------------------------------------------------------------------- matching

def _candidates(n: Num) -> list[tuple[float, str]]:
    """Values a manuscript number could correspond to, with how it was transformed."""
    c = [(n.value, "as written")]
    if n.is_pct or 0 <= n.value <= 100:
        c.append((n.value / 100.0, "as a proportion (text shows a percentage)"))
    if 0 <= n.value <= 1:
        c.append((n.value * 100.0, "as a percentage (text shows a proportion)"))
    return c


_WORD = re.compile(r"[a-z]{3,}")
_STOP = {"the", "and", "for", "was", "were", "with", "that", "this", "from", "within", "per",
         "are", "but", "not", "any", "all", "its", "each", "than", "had", "has", "have",
         "which", "their", "them", "between", "among", "while", "when", "also", "been"}


def _tokens(text: str) -> set[str]:
    """Content words, lightly stemmed, for comparing a sentence with a field name."""
    raw = {w for w in _WORD.findall(re.sub(r"[_.\[\]]+", " ", text.lower())) if w not in _STOP}
    return raw | {w.rstrip("s") for w in raw}


def affinity(n: Num, fact: dict) -> int:
    """How many content words the number's sentence shares with the field's name.

    A number is only credibly "traced" when the field it matched is about the same thing
    the sentence is about. Without this, a large facts bundle will match almost any value
    somewhere, and the report becomes false assurance rather than a check.
    """
    return len(_tokens(n.context) & _tokens(f"{fact['path']} {fact['source']}"))


def match(n: Num, facts: list[dict], rel: float = 5e-3) -> dict | None:
    """Matching code outputs for one number.

    Returns the best candidate annotated with how many DISTINCT fact paths matched and how
    many of those share any vocabulary with the sentence. The caller uses those counts to
    decide between "traced" and "ambiguous"; this function does not decide.
    """
    cands: list[dict] = []
    for target, how in _candidates(n):
        for f in facts:
            v = f["value"]
            if v == target:
                rule, slack = f"exact ({how})", 0.0
            elif round(v, n.decimals) == round(target, n.decimals):
                rule, slack = f"agrees to {n.decimals} dp ({how})", abs(v - target)
            elif n.decimals == 0 and abs(v - target) < 0.5:
                rule, slack = f"agrees to the nearest integer ({how})", abs(v - target)
            elif target != 0 and abs(v - target) / abs(target) <= rel:
                rule, slack = f"within {rel:.1%} ({how})", abs(v - target)
            else:
                continue
            cands.append({**f, "rule": rule, "slack": slack, "affinity": affinity(n, f)})
    if not cands:
        return None
    paths = {c["path"] for c in cands}
    related = [c for c in cands if c["affinity"] > 0]
    pool = related or cands
    best = sorted(pool, key=lambda c: (-c["affinity"], c["slack"]))[0]
    return {**best, "n_paths": len(paths),
            "n_related_paths": len({c["path"] for c in related}),
            "alternatives": sorted(paths - {best["path"]})[:6]}


def near_miss(n: Num, facts: list[dict], window: float = 0.08) -> dict | None:
    """Closest code output within `window` relative distance -- a candidate stale number."""
    best = None
    for target, how in _candidates(n):
        if target == 0:
            continue
        for f in facts:
            d = abs(f["value"] - target) / abs(target)
            if d <= window and (best is None or d < best["distance"]):
                best = {**f, "distance": d, "how": how}
    return best


def classify(n: Num) -> str:
    """Numbers that are expected not to come from analysis code."""
    if NOT_A_RESULT.search(f" {n.raw} ") and not n.is_pct and n.decimals == 0:
        return "year"
    if CITATION_CTX.search(n.context):
        return "reference/version/identifier"
    return "result"


# ---------------------------------------------------------------------------- the map
# Automatic matching is triage: it narrows a manuscript down to the numbers worth looking
# at. It cannot certify a number, because a large enough facts bundle contains a value that
# rounds to almost anything. Certification needs an assertion of provenance, one per
# reported number, which this tool then enforces. That assertion is the map.
#
# A map is a JSON list. Each entry names a snippet of the manuscript and the field that
# produced it:
#   [{"quote": "IRR 1.32", "path": "kit_nb.csv:Kits per resident.IRR"},
#    {"quote": "a 31.8% increase", "path": "kit_nb.csv:Kits per resident.IRR",
#     "transform": "irr_to_pct_change"},
#    {"quote": "24.0% of Wisconsin residents",
#     "path": "facts.json:near.pop_share_within_15mi_any_site"}]
#
# The quote must occur exactly once in the manuscript and contain exactly one number.
# Comparison is at the precision the manuscript itself uses, so "1.32" must agree to two
# decimals with the field's value, and a later rerun that moves it to 1.324 still passes
# while one that moves it to 1.33 fails.

TRANSFORMS: dict[str, Any] = {
    "none": (lambda v: v, "as written"),
    "to_pct": (lambda v: v * 100.0, "proportion reported as a percentage"),
    "from_pct": (lambda v: v / 100.0, "percentage reported as a proportion"),
    "irr_to_pct_change": (lambda v: (v - 1.0) * 100.0, "rate ratio reported as a percentage change"),
    "pct_change_to_irr": (lambda v: v / 100.0 + 1.0, "percentage change reported as a rate ratio"),
    "reciprocal": (lambda v: 1.0 / v if v else float("nan"), "reciprocal"),
    "negate": (lambda v: -v, "sign reversed"),
}


def check_map(text: str, entries: list[dict], facts: list[dict]) -> list[dict]:
    """Enforce each asserted number -> field link. This is what "no mismatch" means."""
    index: dict[str, list[dict]] = {}
    for f in facts:
        index.setdefault(f"{f['source']}:{f['path']}", []).append(f)
    out = []
    for e in entries:
        quote, path = e.get("quote", ""), e.get("path", "")
        tname = e.get("transform", "none")
        row = {"quote": quote, "path": path, "transform": tname, "ok": False, "note": ""}
        occurrences = text.count(quote)
        if not quote or occurrences == 0:
            row["note"] = "quote not found in the manuscript"
            out.append(row); continue
        if occurrences > 1:
            row["note"] = f"quote occurs {occurrences} times; make it unique"
            out.append(row); continue
        nums = extract_numbers(quote, include_words=False)
        if len(nums) != 1:
            row["note"] = f"quote contains {len(nums)} numbers; it must contain exactly one"
            out.append(row); continue
        if tname not in TRANSFORMS:
            row["note"] = f"unknown transform {tname!r}; known: {', '.join(TRANSFORMS)}"
            out.append(row); continue
        if path not in index:
            row["note"] = "field not present in the supplied outputs"
            out.append(row); continue
        fn, desc = TRANSFORMS[tname]
        n = nums[0]
        stated = n.value
        got = [fn(f["value"]) for f in index[path]]
        dp = n.decimals
        hit = next((g for g in got if round(g, dp) == round(stated, dp)), None)
        row.update({"stated": stated, "code_value": got[0] if len(got) == 1 else got,
                    "decimals": dp, "rule": desc})
        if hit is not None:
            row["ok"] = True
            row["note"] = f"agrees to {dp} dp ({desc})"
        else:
            row["note"] = (f"MISMATCH: manuscript says {stated:g}, code gives "
                           f"{', '.join(f'{g:g}' for g in got)} ({desc})")
        out.append(row)
    return out


# ---------------------------------------------------------------------------- arithmetic

PCT_OF = re.compile(
    r"(?P<num>\d{1,3}(?:,\d{3})*|\d+)\s*(?:/|of|out of|\u2044)\s*(?P<den>\d{1,3}(?:,\d{3})*|\d+)"
    r"[^.;)]{0,40}?\(?\s*(?P<pct>\d{1,3}(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)
PCT_BEFORE = re.compile(
    r"(?P<pct>\d{1,3}(?:\.\d+)?)\s*%\s*\(\s*n?\s*=?\s*(?P<num>\d{1,3}(?:,\d{3})*|\d+)\s*(?:/|of)\s*"
    r"(?P<den>\d{1,3}(?:,\d{3})*|\d+)\s*\)",
    re.IGNORECASE,
)
# "Of 222 household contacts, 117 became ... (secondary attack rate = 52.7%)":
# denominator first, then numerator, then the percentage, with prose in between.
DEN_FIRST = re.compile(
    r"\b(?:of|among)\s+(?:the\s+)?(?P<den>\d{1,3}(?:,\d{3})*|\d+)\s+[a-z][^.;:]{0,70}?[,;]?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})*|\d+)\s+[a-z][^.;:()]{0,90}?\(?[^.;:()]{0,40}?"
    r"(?P<pct>\d{1,3}(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)

# "2,856 potential larval habitats, of which 653 (23%) ..." and
# "... was 2,856, of which 23% (n=653) had larvae" -- either order after "of which".
OF_WHICH_NUM_FIRST = re.compile(
    r"(?P<den>\d{1,3}(?:,\d{3})*|\d+)[^.;:]{0,60}?,?\s*of which\s*\(?n?\s*=?\s*"
    r"(?P<num>\d{1,3}(?:,\d{3})*|\d+)\s*\(?\s*(?P<pct>\d{1,3}(?:\.\d+)?)\s*%",
    re.IGNORECASE,
)
OF_WHICH_PCT_FIRST = re.compile(
    r"(?P<den>\d{1,3}(?:,\d{3})*|\d+)[^.;:]{0,60}?,?\s*of which\s*(?P<pct>\d{1,3}(?:\.\d+)?)\s*%"
    r"\s*\(\s*n?\s*=?\s*(?P<num>\d{1,3}(?:,\d{3})*|\d+)\s*\)",
    re.IGNORECASE,
)

# "55% (n=15,199) and 45% (n=12,543)": complementary shares whose counts imply a total.
COMPLEMENTARY = re.compile(
    r"(?P<p1>\d{1,3}(?:\.\d+)?)\s*%\s*\(\s*n?\s*=?\s*(?P<n1>\d{1,3}(?:,\d{3})*|\d+)\s*\)"
    r"[^.;:]{0,30}?\b(?:and|versus|vs\.?)\b[^.;:]{0,30}?"
    r"(?P<p2>\d{1,3}(?:\.\d+)?)\s*%\s*\(\s*n?\s*=?\s*(?P<n2>\d{1,3}(?:,\d{3})*|\d+)\s*\)",
    re.IGNORECASE,
)

CI_RE = re.compile(
    r"(?P<est>-?\d+(?:\.\d+)?)\s*(?:\(|,)?\s*(?:95\s*%\s*(?:CI|confidence interval)\s*)"
    r"(?P<lo>-?\d+(?:\.\d+)?)\s*(?:to|\u2013|\u2014|-|,)\s*(?P<hi>-?\d+(?:\.\d+)?)",
    re.IGNORECASE,
)


def arithmetic_checks(text: str) -> list[dict]:
    """Verify the manuscript's own stated fractions and intervals."""
    out = []
    for rx, name in ((PCT_OF, "n/N (x%)"), (PCT_BEFORE, "x% (n/N)"),
                     (DEN_FIRST, "of N ..., n ... (x%)"),
                     (OF_WHICH_NUM_FIRST, "N, of which n (x%)"),
                     (OF_WHICH_PCT_FIRST, "N, of which x% (n)")):
        for m in rx.finditer(text):
            num = float(m.group("num").replace(",", ""))
            den = float(m.group("den").replace(",", ""))
            pct = float(m.group("pct"))
            if den == 0:
                continue
            got = num / den * 100
            dp = len(m.group("pct").split(".")[1]) if "." in m.group("pct") else 0
            ok = round(got, dp) == round(pct, dp) or abs(got - pct) < 0.5 * 10 ** -dp * 10
            out.append({"kind": "proportion", "pattern": name, "claim": m.group(0).strip(),
                        "stated_pct": pct, "computed_pct": round(got, max(dp, 2)),
                        "numerator": num, "denominator": den, "ok": bool(ok),
                        "position": m.start()})
    for m in COMPLEMENTARY.finditer(text):
        p1, p2 = float(m.group("p1")), float(m.group("p2"))
        n1 = float(m.group("n1").replace(",", ""))
        n2 = float(m.group("n2").replace(",", ""))
        # A genuine two-way split sums to 100 up to the rounding of its two parts, and no
        # further. A looser window swallows pairs of unrelated RATES -- "40.6% of contacts
        # of vaccinated index cases and 58.2% of contacts of unvaccinated" sums to 98.8 and
        # partitions nothing, so an implied total from it would be meaningless.
        dp1 = len(m.group("p1").split(".")[1]) if "." in m.group("p1") else 0
        dp2 = len(m.group("p2").split(".")[1]) if "." in m.group("p2") else 0
        tol = 0.5 * 10 ** -dp1 + 0.5 * 10 ** -dp2 + 1e-9
        if abs(p1 + p2 - 100.0) > tol:
            continue        # not a complementary pair; nothing to conclude
        total = n1 + n2
        share = n1 / total * 100 if total else 0.0
        ok = abs(share - p1) <= max(0.5, 0.5 * 10 ** -dp1)
        out.append({"kind": "complementary shares", "pattern": "x% (n) and y% (m)",
                    "claim": " ".join(m.group(0).split()),
                    "stated_pct": p1, "computed_pct": round(share, 2),
                    "numerator": n1, "denominator": total, "ok": bool(ok),
                    "implied_total": total,
                    "note": f"the two counts imply a total of {total:,.0f}; "
                            f"check this against the total stated elsewhere",
                    "position": m.start()})

    for m in CI_RE.finditer(text):
        est, lo, hi = (float(m.group(k)) for k in ("est", "lo", "hi"))
        ok = lo <= est <= hi
        out.append({"kind": "interval", "pattern": "estimate (95% CI lo-hi)",
                    "claim": " ".join(m.group(0).split()), "estimate": est, "lo": lo, "hi": hi,
                    "ok": bool(ok),
                    "note": "" if ok else "the point estimate falls outside its own interval",
                    "position": m.start()})
    return out


def restated_values(text: str, nums: list[Num], labels: Iterable[str], window: int = 45) -> list[dict]:
    """Find a labelled quantity stated with two different values in different places.

    `labels` are phrases naming one quantity, e.g. "secondary attack rate" or "specimens".
    For each occurrence of the label, only the NEAREST number is taken, and only if no other
    number sits between the two -- so "SAR = 52.7%" binds 52.7 to SAR, while the 46.1 and
    59.3 of its confidence interval, and the 4.3 of the serial interval that follows, do not.

    A quantity quoted as 27,418 in the abstract and 27,742 in the results is flagged here.
    """
    out = []
    for lab in labels:
        pairs: dict[float, Num] = {}
        for m in re.finditer(re.escape(lab), text, re.IGNORECASE):
            best: Num | None = None
            best_gap = window + 1
            for n in nums:
                gap = n.start - m.end() if n.start >= m.end() else m.start() - n.end
                if gap < 0 or gap > window:
                    continue
                # Reject if another number lies between the label and this one.
                lo, hi = (m.end(), n.start) if n.start >= m.end() else (n.end, m.start())
                if any(lo <= o.start < hi and o is not n for o in nums):
                    continue
                if gap < best_gap:
                    best, best_gap = n, gap
            if best is not None:
                pairs.setdefault(round(best.value, 6), best)
        if len(pairs) > 1:
            out.append({"label": lab,
                        "values": [{"value": v, "raw": n.raw, "section": n.section,
                                    "context": n.context} for v, n in sorted(pairs.items())]})
    return out


# ---------------------------------------------------------------------------- report

def run(text: str, facts: list[dict], labels: Iterable[str] = (),
        mapping: list[dict] | None = None) -> dict:
    nums = extract_numbers(text)
    rows = []
    for n in nums:
        kind = classify(n)
        hit = match(n, facts) if facts else None
        miss = None if hit or not facts else near_miss(n, facts)
        if hit is None:
            status = "possible mismatch" if miss else "untraceable"
        elif hit["affinity"] > 0 and hit["n_related_paths"] == 1:
            status = "traced"
        elif hit["affinity"] > 0:
            status = "ambiguous"          # several related fields match
        else:
            status = "ambiguous"          # matched only fields unrelated to the sentence
        rows.append({
            "value": n.value, "raw": n.raw, "section": n.section, "context": n.context,
            "category": kind, "status": status,
            "affinity": hit["affinity"] if hit else 0,
            "n_paths": hit["n_paths"] if hit else 0,
            "alternatives": hit["alternatives"] if hit else [],
            "matched_path": hit["path"] if hit else None,
            "matched_source": hit["source"] if hit else None,
            "rule": hit["rule"] if hit else None,
            "nearest_value": miss["value"] if miss else None,
            "nearest_path": miss["path"] if miss else None,
            "nearest_source": miss["source"] if miss else None,
        })
    arith = arithmetic_checks(text)
    mapped = check_map(text, mapping or [], facts)
    # A number pinned by the map and verified is traced, whatever the auto-matcher thought.
    for m in mapped:
        if not m["ok"]:
            continue
        for r in rows:
            if r["raw"] in m["quote"] and m["quote"] in r["context"]:
                r["status"] = "traced"
                r["matched_source"], r["matched_path"] = m["path"].split(":", 1)
                r["rule"] = f"pinned by map ({m['rule']})"
                break
    return {"numbers": rows, "arithmetic": arith, "mapped": mapped,
            "restated": restated_values(text, nums, labels),
            "summary": _summary(rows, arith, mapped)}


def _summary(rows: list[dict], arith: list[dict], mapped: list[dict] | None = None) -> dict:
    res = [r for r in rows if r["category"] == "result"]
    return {
        "numbers_found": len(rows),
        "results_to_trace": len(res),
        "traced": sum(r["status"] == "traced" for r in res),
        "ambiguous": sum(r["status"] == "ambiguous" for r in res),
        "possible_mismatch": sum(r["status"] == "possible mismatch" for r in res),
        "untraceable": sum(r["status"] == "untraceable" for r in res),
        "excluded_years_and_citations": len(rows) - len(res),
        "arithmetic_checked": len(arith),
        "arithmetic_failed": sum(not a["ok"] for a in arith),
        "mapped_claims": len(mapped or []),
        "mapped_verified": sum(m["ok"] for m in (mapped or [])),
        "mapped_failed": sum(not m["ok"] for m in (mapped or [])),
    }


def to_markdown(result: dict, title: str) -> str:
    s = result["summary"]
    L = [f"# Number trace: {title}", "",
         f"- Numbers found in the text: **{s['numbers_found']}** "
         f"({s['excluded_years_and_citations']} set aside as years, citations, versions or identifiers)",
         f"- Results to trace: **{s['results_to_trace']}**",
         f"- Traced to a code output: **{s['traced']}**",
         f"- Ambiguous (matched, but not to a field about the same thing, or to several): "
         f"**{s['ambiguous']}**",
         f"- Possible mismatch (close to a code output but not equal): **{s['possible_mismatch']}**",
         f"- Untraceable (no candidate in the supplied outputs): **{s['untraceable']}**",
         f"- Internal arithmetic claims checked: **{s['arithmetic_checked']}**, "
         f"failed: **{s['arithmetic_failed']}**", ""]
    implied = [a for a in result["arithmetic"] if a["kind"] == "complementary shares"]
    bad = [a for a in result["arithmetic"] if not a["ok"]]
    if s.get("mapped_claims"):
        L += [f"- Pinned by the provenance map: **{s['mapped_verified']} verified**, "
              f"**{s['mapped_failed']} failed**", ""]
        L += ["## Pinned claims", "",
              "Each row is an asserted link between a sentence and the field that produced it, "
              "checked at the precision the manuscript uses.", "",
              "| | quote | field | result |", "|---|---|---|---|"]
        for m in result["mapped"]:
            L.append(f"| {'PASS' if m['ok'] else '**FAIL**'} | `{m['quote']}` | "
                     f"`{m['path']}` | {m['note']} |")
        L.append("")
    L += ["## Internal arithmetic", ""]
    if not result["arithmetic"]:
        L.append("No `n/N (x%)` or `estimate (95% CI lo-hi)` claims were found to check.")
    elif not bad:
        L.append(f"All {len(result['arithmetic'])} checked claims agree with their own numbers.")
    else:
        L.append("| claim | stated | computed |")
        L.append("|---|---|---|")
        for a in bad:
            if a["kind"] == "proportion":
                L.append(f"| `{a['claim']}` | {a['stated_pct']}% | "
                         f"{a['computed_pct']}% ({a['numerator']:g}/{a['denominator']:g}) |")
            else:
                L.append(f"| `{a['claim']}` | est {a['estimate']} | interval {a['lo']} to {a['hi']} — {a['note']} |")
    if implied:
        L += ["", "**Totals implied by complementary shares** (compare with the total the text states):", ""]
        for a in implied:
            L.append(f"- `{a['claim'][:90]}` implies a total of **{a['implied_total']:,.0f}**")
    L.append("")
    if result["restated"]:
        L += ["## One quantity, more than one value", ""]
        for r in result["restated"]:
            L.append(f"**{r['label']}**")
            for v in r["values"]:
                L.append(f"- `{v['raw']}` in *{v['section'] or 'unknown section'}*: {v['context']}")
            L.append("")
    amb = [r for r in result["numbers"]
           if r["status"] == "ambiguous" and r["category"] == "result"]
    if amb:
        L += ["## Ambiguous", "",
              "A value in the outputs rounds to each of these, but the field it matched is "
              "not about what the sentence is about, or several fields match equally. These "
              "are NOT verified. Pin each one with an explicit --map entry.", "",
              "| in text | best guess | fields matching | context |", "|---|---|---|---|"]
        for r in amb:
            L.append(f"| `{r['raw']}` | `{r['matched_source']}:{r['matched_path']}` | "
                     f"{r['n_paths']} | {r['context'][:85]} |")
        L.append("")
    mism = [r for r in result["numbers"]
            if r["status"] == "possible mismatch" and r["category"] == "result"]
    if mism:
        L += ["## Possible mismatches", "",
              "Each of these is close to a value the code produced, but not equal to it "
              "under any rounding rule. Check whether the text predates a rerun.", "",
              "| in text | nearest code value | where | context |", "|---|---|---|---|"]
        for r in mism:
            L.append(f"| `{r['raw']}` | {r['nearest_value']:.6g} | "
                     f"`{r['nearest_source']}:{r['nearest_path']}` | {r['context'][:90]} |")
        L.append("")
    untr = [r for r in result["numbers"]
            if r["status"] == "untraceable" and r["category"] == "result"]
    if untr:
        L += ["## Untraceable", "",
              "No value in the supplied outputs rounds to these. Some will be legitimate "
              "(figures quoted from other papers, counts stated only in prose); the rest need "
              "a script that produces them.", "",
              "| in text | section | context |", "|---|---|---|"]
        for r in untr:
            L.append(f"| `{r['raw']}` | {r['section'] or '-'} | {r['context'][:110]} |")
        L.append("")
    tr = [r for r in result["numbers"]
          if r["status"] == "traced" and r["category"] == "result"]
    if tr:
        L += ["## Traced", "", "| in text | where | rule |", "|---|---|---|"]
        for r in tr:
            L.append(f"| `{r['raw']}` | `{r['matched_source']}:{r['matched_path']}` | {r['rule']} |")
        L.append("")
    return "\n".join(L)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--text", required=True, help="manuscript as plain text")
    ap.add_argument("--facts", nargs="*", default=[], help="facts.json / model .csv files from the pipeline")
    ap.add_argument("--label", action="append", default=[],
                    help="a quantity to check for being restated with different values "
                         "(repeatable), e.g. --label 'secondary attack rate'")
    ap.add_argument("--map", dest="map_file",
                    help="JSON list pinning each reported number to the field that produced it")
    ap.add_argument("--report", help="write a markdown report here")
    ap.add_argument("--json", dest="json_out", help="write the full result as JSON here")
    a = ap.parse_args(argv)

    text = pathlib.Path(a.text).read_text(encoding="utf-8", errors="replace")
    mapping = json.loads(pathlib.Path(a.map_file).read_text()) if a.map_file else []
    result = run(text, load_facts(a.facts), a.label, mapping)
    md = to_markdown(result, pathlib.Path(a.text).name)
    if a.report:
        pathlib.Path(a.report).write_text(md)
        print(f"report: {a.report}")
    if a.json_out:
        pathlib.Path(a.json_out).write_text(json.dumps(result, indent=1))
        print(f"json: {a.json_out}")
    if not a.report and not a.json_out:
        print(md)
    s = result["summary"]
    print(f"\n{s['traced']}/{s['results_to_trace']} traced; {s['ambiguous']} ambiguous; "
          f"{s['possible_mismatch']} possible mismatch; {s['untraceable']} untraceable; "
          f"{s['arithmetic_failed']} arithmetic failures", file=sys.stderr)
    if s.get("mapped_claims"):
        print(f"pinned: {s['mapped_verified']} verified, {s['mapped_failed']} failed", file=sys.stderr)
    return 1 if (s["arithmetic_failed"] or s["possible_mismatch"] or s.get("mapped_failed")) else 0


if __name__ == "__main__":
    sys.exit(main())
