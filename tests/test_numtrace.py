"""Tests for the number tracer.

The cases that matter are the ones where the tool must NOT claim success: a stale number
that happens to resemble a code output, a quote that is ambiguous, a percentage matched
against an unrelated field. A tracer that reports everything as traced is worse than none.
"""
from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "trace"))
import numtrace as nt  # noqa: E402


def facts(**kw):
    return [{"value": float(v), "path": k, "source": "facts.json"} for k, v in kw.items()]


# ------------------------------------------------------------------ extraction
@pytest.mark.parametrize("text,want", [
    ("52.7%", [52.7]),
    ("1,234 kits", [1234.0]),
    ("1.26-1.38", [1.26, 1.38]),          # a range hyphen is not a minus sign
    ("rho = -0.14", [-0.14]),
    ("\u22120.0054 logit", [-0.0054]),    # Unicode minus is a sign
    ("P < 10\u207b\u00b9\u2075", [10.0]),
    ("1e-5", [1e-5]),
])
def test_extract_values(text, want):
    assert [n.value for n in nt.extract_numbers(text, include_words=False)] == want


def test_written_numbers_are_found():
    vals = [n.value for n in nt.extract_numbers("twenty-three boosted trees")]
    assert 23.0 in vals


def test_decimals_drive_the_comparison_precision():
    n, = nt.extract_numbers("52.70%", include_words=False)
    assert n.decimals == 2
    n2, = nt.extract_numbers("53%", include_words=False)
    assert n2.decimals == 0


def test_years_are_not_treated_as_results():
    n, = nt.extract_numbers("collected in 2025 across", include_words=False)
    assert nt.classify(n) == "year"


def test_version_strings_are_not_treated_as_results():
    nums = nt.extract_numbers("analysed in R 4.3.1 with", include_words=False)
    assert all(nt.classify(n) == "reference/version/identifier" for n in nums)


# ------------------------------------------------------------------ arithmetic
def test_catches_a_wrong_proportion():
    bad = nt.arithmetic_checks("Of 222 household contacts, 140 became cases (52.7%).")
    assert any(not a["ok"] for a in bad)


def test_accepts_a_correct_proportion():
    ok = nt.arithmetic_checks("Of 222 household contacts, 117 became cases (52.7%).")
    props = [a for a in ok if a["kind"] == "proportion"]
    assert props and all(a["ok"] for a in props)


def test_catches_an_estimate_outside_its_own_interval():
    bad = nt.arithmetic_checks("the odds ratio was 0.40 (95% CI 0.50-0.90)")
    assert any(a["kind"] == "interval" and not a["ok"] for a in bad)


def test_complementary_shares_imply_a_total():
    out = nt.arithmetic_checks("55% (n=15,199) and 45% (n=12,543) of the larvae")
    comp = [a for a in out if a["kind"] == "complementary shares"]
    assert comp and comp[0]["implied_total"] == 27742.0


def test_non_complementary_pair_is_not_treated_as_a_split():
    """Two percentages that do not sum to 100 describe different things; imply nothing."""
    out = nt.arithmetic_checks("40.6% (n=28) and 58.2% (n=61) of contacts")
    assert not [a for a in out if a["kind"] == "complementary shares"]


# ------------------------------------------------------------------ restatement
def test_detects_one_quantity_with_two_values():
    text = ("A total of 27,418 larval specimens were collected. "
            "Later: a total of 27,742 specimens of Culicidae were collected.")
    out = nt.restated_values(text, nt.extract_numbers(text), ["specimens"])
    assert out and {v["value"] for v in out[0]["values"]} == {27418.0, 27742.0}


def test_consistent_restatement_is_not_flagged():
    text = "The SAR was 52.7% overall. The overall SAR was 52.7% (95% CI 46.1-59.3)."
    assert nt.restated_values(text, nt.extract_numbers(text), ["SAR was"]) == []


def test_restatement_does_not_bind_to_an_interval_bound():
    """52.7 binds to SAR; the 46.1 of its CI must not be read as a second value of SAR."""
    text = "secondary attack rate 52.7% (95% CI 46.1-59.3)"
    assert nt.restated_values(text, nt.extract_numbers(text), ["secondary attack rate"]) == []


# ------------------------------------------------------------------ matching
def test_an_unrelated_field_does_not_count_as_traced():
    """The heart of it: a number must not be certified by a field about something else."""
    text = "the reference block group had kit access of 1.92 kits per 1,000 residents"
    f = facts(moran_I=1.92)                      # same value, unrelated quantity
    rows = nt.run(text, f)["numbers"]
    hit = next(r for r in rows if r["raw"] == "1.92")
    assert hit["status"] == "ambiguous", hit


def test_a_related_field_counts_as_traced():
    text = "kit access at the reference block group was 1.92 kits per 1,000 residents"
    f = facts(reference_kits_per_1000=1.9234)
    rows = nt.run(text, f)["numbers"]
    hit = next(r for r in rows if r["raw"] == "1.92")
    assert hit["status"] == "traced"
    assert hit["rule"].startswith("agrees to 2 dp")


def test_a_stale_number_is_reported_as_a_possible_mismatch():
    text = "kit access at the reference block group was 1.92 kits per 1,000 residents"
    f = facts(reference_kits_per_1000=1.8012)    # moved by a rerun, beyond rounding
    rows = nt.run(text, f)["numbers"]
    hit = next(r for r in rows if r["raw"] == "1.92")
    assert hit["status"] == "possible mismatch"
    assert hit["nearest_value"] == pytest.approx(1.8012)


# ------------------------------------------------------------------ the map
def test_map_verifies_a_correct_claim():
    text = "the rate ratio was IRR 1.32 per doubling"
    rows = nt.check_map(text, [{"quote": "IRR 1.32", "path": "facts.json:irr"}], facts(irr=1.3181))
    assert rows[0]["ok"], rows[0]["note"]


def test_map_fails_a_stale_claim_and_reports_both_values():
    text = "the rate ratio was IRR 1.32 per doubling"
    rows = nt.check_map(text, [{"quote": "IRR 1.32", "path": "facts.json:irr"}], facts(irr=1.41))
    assert not rows[0]["ok"]
    assert "1.32" in rows[0]["note"] and "1.41" in rows[0]["note"]


def test_map_rejects_a_quote_that_is_not_unique():
    text = "the SAR was 52.7%. Again, the SAR was 52.7%."
    rows = nt.check_map(text, [{"quote": "52.7%", "path": "facts.json:sar"}], facts(sar=52.7))
    assert not rows[0]["ok"] and "occurs 2 times" in rows[0]["note"]


def test_map_rejects_a_quote_with_two_numbers():
    rows = nt.check_map("CI 1.26-1.38 wide", [{"quote": "1.26-1.38", "path": "facts.json:lo"}],
                        facts(lo=1.26))
    assert not rows[0]["ok"] and "2 numbers" in rows[0]["note"]


def test_map_rejects_a_quote_that_is_absent():
    rows = nt.check_map("nothing here", [{"quote": "IRR 9.99", "path": "facts.json:irr"}],
                        facts(irr=1.0))
    assert not rows[0]["ok"] and "not found" in rows[0]["note"]


def test_map_reports_a_missing_field():
    rows = nt.check_map("IRR 1.32", [{"quote": "IRR 1.32", "path": "facts.json:absent"}],
                        facts(irr=1.32))
    assert not rows[0]["ok"] and "not present" in rows[0]["note"]


@pytest.mark.parametrize("transform,code_value,quote", [
    ("irr_to_pct_change", 1.318, "a 31.8% increase"),
    ("to_pct", 0.527, "52.7% of contacts"),
    ("from_pct", 52.7, "a proportion of 0.527"),
    ("negate", 0.14, "rho = -0.14"),
])
def test_map_transforms(transform, code_value, quote):
    rows = nt.check_map(quote, [{"quote": quote, "path": "facts.json:v", "transform": transform}],
                        facts(v=code_value))
    assert rows[0]["ok"], rows[0]["note"]


def test_map_rejects_an_unknown_transform():
    rows = nt.check_map("IRR 1.32", [{"quote": "IRR 1.32", "path": "facts.json:irr",
                                      "transform": "nonsense"}], facts(irr=1.32))
    assert not rows[0]["ok"] and "unknown transform" in rows[0]["note"]


def test_map_comparison_respects_stated_precision():
    """1.32 in the text accepts 1.3181; it must not accept 1.33."""
    q = [{"quote": "IRR 1.32", "path": "facts.json:irr"}]
    assert nt.check_map("IRR 1.32", q, facts(irr=1.3181))[0]["ok"]
    assert not nt.check_map("IRR 1.32", q, facts(irr=1.33))[0]["ok"]


def test_a_pinned_claim_overrides_an_ambiguous_auto_match():
    text = "the reference block group had kit access of 1.92 kits per 1,000 residents"
    f = facts(moran_I=1.92, reference_kits_per_1000=1.9234)
    res = nt.run(text, f, mapping=[{"quote": "of 1.92 kits",
                                    "path": "facts.json:reference_kits_per_1000"}])
    hit = next(r for r in res["numbers"] if r["raw"] == "1.92")
    assert hit["status"] == "traced" and "pinned by map" in hit["rule"]


def test_summary_counts_add_up():
    text = "values 1.92 and 7.77 and 52.7% here"
    res = nt.run(text, facts(a=1.92, b=99.0))
    s = res["summary"]
    assert s["traced"] + s["ambiguous"] + s["possible_mismatch"] + s["untraceable"] == s["results_to_trace"]
