# `numtrace` — tracing reported numbers back to the code that produced them

```bash
python3 -I trace/numtrace.py --text manuscript.txt \
    --facts out/kit_volume/facts.json out/kit_volume/kit_nb.csv \
    --map trace/maps/tick_paper.json \
    --report trace_report.md
```

Exits non-zero if any pinned claim fails, any internal arithmetic fails, or any number looks
stale — so it can gate a submission in CI.

## What it does

Three checks, reported separately because they carry different weight.

### 1. Internal arithmetic — needs no data and no code

The manuscript either agrees with itself or it does not. The tool verifies:

- stated fractions: `Of 222 household contacts, 117 became cases (52.7%)` asserts
  117/222 = 52.7%, and it checks out;
- confidence intervals that do not contain their own point estimate;
- complementary shares: `55% (n=15,199) and 45% (n=12,543)` implies a total of 27,742,
  which you can then compare with the total the paper states elsewhere;
- one labelled quantity given two different values in two places.

This check found a real discrepancy in a posted preprint: a specimen total given as
**27,418** in the abstract and **27,742** in the results, with the component counts
independently implying 27,742.

### 2. The provenance map — what "no mismatch" actually means

**Automatic matching cannot certify a number.** A facts bundle of any size contains a value
that rounds to almost anything: in testing, a stale `1.92` matched an unrelated model's
Moran's I, and a stale `28.6%` matched a regional median. A tool that called those "traced"
would be worse than no tool, because it would manufacture confidence.

So certification is an explicit assertion of provenance, one per reported number, which the
tool enforces:

```json
[
 {"quote": "IRR 1.32", "path": "kit_nb.csv:Kits per resident.IRR"},
 {"quote": "a 31.8% increase", "path": "kit_nb.csv:Kits per resident.IRR",
  "transform": "irr_to_pct_change"},
 {"quote": "Only 24.0% of Wisconsin residents",
  "path": "facts.json:near.pop_share_within_15mi_any_site"}
]
```

Each quote must occur exactly once in the manuscript and contain exactly one number; the
tool refuses the entry otherwise rather than guessing. Comparison is at the precision the
manuscript itself uses, so `1.32` accepts a code value of 1.3181 and rejects 1.33 — a rerun
that moves a figure within its last printed digit passes, one that moves it beyond fails.

When a claim fails, **both values are reported**:

```
FAIL | kit access of 1.92 kits | facts.json:reference_kits_per_1000 |
       MISMATCH: manuscript says 1.92, code gives 1.64766 (as written)
```

`transform` handles the usual reporting conventions: `to_pct`, `from_pct`,
`irr_to_pct_change`, `pct_change_to_irr`, `reciprocal`, `negate`.

### 3. Automatic triage — narrowing down what to look at

Every remaining number is classified:

- **traced** — a value in the outputs rounds to it, and the field it matched shares
  vocabulary with the sentence, and no other related field matches;
- **ambiguous** — something matched, but the field is not about what the sentence is about,
  or several fields match equally. **Not verified.** Pin these with a map entry;
- **possible mismatch** — close to a code output (within 8%) but not equal under any
  rounding rule. The dangerous case: a figure left behind by a rerun;
- **untraceable** — nothing in the outputs rounds to it. Not the same as wrong: sample
  sizes quoted from cited work, and counts stated only in prose, land here legitimately.

Years, version strings, DOIs, grant numbers and accession numbers are set aside and
excluded from the counts, so the report does not cry wolf.

## Using it on a new paper

1. Make the analysis write a machine-readable record of everything it reports — the
   pattern this repository already uses, `facts.json` plus the model tables. A number that
   is not in such a file cannot be traced, only read off a figure.
2. Run with `--facts` alone and read the report.
3. Work through the ambiguous and untraceable lists, adding a `--map` entry for each number
   that a script does produce. The map is the audit trail: it is reviewable, it is diffable,
   and re-running it after any change to the data or code re-checks every claim at once.
4. Put it in CI. A non-zero exit means a reported number no longer matches the code.

## Limits, stated plainly

- It reads plain text. Export the manuscript first; numbers inside figure images are
  invisible to it.
- It cannot know a number is *right*, only that it matches what the code produced. If the
  code is wrong, the trace passes.
- Table-only numbers need the table exported as text.
- An unmapped number is not verified, however the triage classified it.
