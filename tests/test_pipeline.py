"""End-to-end: the kit-access pipeline runs from a clean checkout on synthetic fixtures.

This is a smoke test, and it is worth being clear about what it does and does not show.

IT SHOWS: every script executes; every column each script reads exists under the name it
expects; every assert in the pipeline holds; R is reachable and the negative binomial,
GAM and Moran's I steps all converge; the expected output files appear.

IT DOES NOT SHOW: that any number is correct. The inputs are random (tests/fixtures.py).
Verifying the study's numbers needs the restricted data and the provenance map under
trace/ -- see trace/README.md.

Skipped unless R and the model packages are present; marked slow (the R step fits
seventeen models and a GAM, which takes a few minutes).
"""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))
import fixtures  # noqa: E402

R_PACKAGES = ("MASS", "mgcv", "spdep")


def _r_ready() -> bool:
    if not shutil.which("Rscript"):
        return False
    expr = ";".join(f'if(!requireNamespace("{p}",quietly=TRUE)) quit(status=1)' for p in R_PACKAGES)
    return subprocess.run(["Rscript", "-e", expr], capture_output=True).returncode == 0


needs_r = pytest.mark.skipif(not _r_ready(),
                             reason=f"needs Rscript with {', '.join(R_PACKAGES)}")


def _run(*args: str) -> subprocess.CompletedProcess:
    """Run a pipeline script the way run_kit_access.sh does, and surface R's own error."""
    p = subprocess.run([sys.executable, "-I", *map(str, args)], capture_output=True, text=True,
                       cwd=REPO)
    if p.returncode:
        pytest.fail(f"{args[0]} failed\n--- stdout ---\n{p.stdout[-3000:]}"
                    f"\n--- stderr ---\n{p.stderr[-3000:]}")
    return p


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> dict:
    d = tmp_path_factory.mktemp("tics_fixture")
    paths = fixtures.build(d)
    out = d / "out" / "kit_volume"
    out.mkdir(parents=True)
    (d / "out" / "figures").mkdir(parents=True)
    return {**paths, "root": str(d), "kv": str(out), "figs": str(d / "out" / "figures")}


@pytest.fixture(scope="module")
def prepped(built) -> dict:
    _run(REPO / "kit_access" / "kit_volume_prep.py", built["xlsx"], built["tracking"],
         built["old_sites"], built["new_coords"], built["bg_model_input"], built["census"], built["kv"])
    return built


def test_fixture_marks_itself_as_synthetic(built):
    marker = pathlib.Path(built["marker"])
    assert marker.exists()
    assert "not study data" in marker.read_text().lower()


def test_fixture_reproduces_the_2025_site_roster(built):
    import pandas as pd
    t = pd.read_csv(built["tracking"])
    assert len(t) == 36
    assert t.Type.value_counts().to_dict() == {"Clinic": 25, "Parks_and_Rec": 7, "Community_box": 4}
    assert (t.Kits_sent >= 10).all(), "the study distributed kits only where at least 10 were sent"


@pytest.mark.parametrize("name", ["kit_sites_2025.csv", "bg_kit_input.csv",
                                  "site_kit_input.csv", "site_demand_by_kernel.csv"])
def test_prep_writes_its_outputs(prepped, name):
    assert (pathlib.Path(prepped["kv"]) / name).stat().st_size > 0


def test_prep_builds_every_kernel_column(prepped):
    import pandas as pd
    bg = pd.read_csv(pathlib.Path(prepped["kv"]) / "bg_kit_input.csv", nrows=5)
    for prefix in ("ak_", "as_", "ac_", "sc_", "pp_", "acwi_"):
        assert sum(c.startswith(prefix) for c in bg.columns) == 13, \
            f"expected 13 {prefix}* columns, one per kernel"


def test_prep_flags_the_michigan_border_site(prepped):
    import pandas as pd
    s = pd.read_csv(pathlib.Path(prepped["kv"]) / "kit_sites_2025.csv")
    assert not s.loc[s.site == "MMC-Dickinson", "in_wisconsin"].iloc[0]
    assert s.loc[s.site != "MMC-Dickinson", "in_wisconsin"].all()


@needs_r
@pytest.mark.slow
def test_models_run_and_write_the_model_table(prepped):
    _run(REPO / "kit_access" / "kit_volume_models.py", prepped["xlsx"], prepped["kv"], prepped["census"])
    kv = pathlib.Path(prepped["kv"])
    for name in ("kit_nb.csv", "kernel_profile.csv", "facts.json", "access_fifths.csv",
                 "area_yield.csv", "site_kit_adjusted.csv", "regional_medians.csv"):
        assert (kv / name).stat().st_size > 0, f"{name} was not written"

    import pandas as pd
    r = pd.read_csv(kv / "kit_nb.csv")
    # Every model named in the script's docstring must appear in the table.
    for m in ("No effort term", "October model: three nearest-site distances",
              "Kits per resident", "Site access + kits per site",
              "Kits per resident + county fixed effects",
              "Kits per resident + smooth spatial surface"):
        assert m in set(r.model), f"model missing from kit_nb.csv: {m}"
    assert r.IRR.notna().all() and (r.IRR > 0).all()
    assert (r.lo <= r.IRR).all() and (r.IRR <= r.hi).all(), "an IRR falls outside its own CI"

    facts = json.loads((kv / "facts.json").read_text())
    assert facts["n_sites"] == 36
    assert facts["kernel"] in {f"pow{b}" for b in ("0p5", "1p0", "1p5", "2p0", "2p5", "3p0")} | \
        {f"half{h}" for h in ("5", "7p5", "10", "15", "20", "30", "50")}
    assert 0 <= facts["near"]["pop_share_within_15mi_any_site"] <= 100


@needs_r
@pytest.mark.slow
def test_findings_figure_is_written(prepped):
    stem = pathlib.Path(prepped["figs"]) / "fig4"
    _run(REPO / "kit_access" / "plot_kit_findings.py", prepped["kv"], stem)
    for ext in ("png", "svg", "pdf"):
        assert stem.with_suffix(f".{ext}").stat().st_size > 0
