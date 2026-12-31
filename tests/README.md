# Tests

```bash
pip install -r requirements.txt && pip install pytest
python3 -m pytest tests -m "not slow"   # unit tests only, about a second
python3 -m pytest tests                 # adds the end-to-end run (needs R)
```

94 tests. Three kinds, and they prove different things.

## Unit tests — `test_units.py` (48)

Correctness checks on the pipeline's pure functions: the great-circle distance, the
thirteen distance kernels, the E2SFCA algebra, the population-weighted median, and the
single-linkage clustering that forms distribution areas.

These test **the code as it ships**. `extract.py` parses each analysis script with `ast`
and executes only its imports, constants and function definitions, so the functions under
test are the ones in `kit_access/`, not a copy that could drift from them. The scripts read
`sys.argv` at module level and so cannot be imported; this is why.

Every expected value is derived independently — from the closed form of the formula, from a
defining property (a half-distance kernel must halve at its half-distance), or from a
conservation identity — never from a previous run of this pipeline. For example, the
E2SFCA test asserts that summing kits-per-resident over residents returns the kits that
went in, which is the identity the whole measure rests on.

## Tracer tests — `test_numtrace.py` (36)

Cover `trace/numtrace.py`. Most of them check that the tracer does **not** claim success:
that a stale number matching an unrelated field is reported as ambiguous rather than
traced, that a non-unique quote is refused, that a percentage is not silently matched
against a rate. See `trace/README.md`.

## End-to-end — `test_pipeline.py` (10, `slow`)

Runs `kit_volume_prep.py`, `kit_volume_models.py` and `plot_kit_findings.py` in order on
synthetic fixtures, then checks the outputs: every model named in the docstring is present
in `kit_nb.csv`, no IRR falls outside its own confidence interval, `facts.json` carries the
36 sites and a kernel from the declared grid, and the figure is written in all three
formats. Skipped automatically when `Rscript` or `MASS`/`mgcv`/`spdep` are missing.

**What it shows:** every script executes; every column each one reads exists under the name
it expects; every `assert` in the pipeline holds; the negative binomial models, the GAM
spatial surface and Moran's I all converge; the expected files appear.

**What it does not show:** that any number is correct. The inputs are random.

## Fixtures — `fixtures.py`

```bash
python3 -I tests/fixtures.py /tmp/fx
```

Writes a complete set of inputs matching the schema of the restricted data: the submissions
workbook with its `By_7.5mi_buffer` sheet, the kit-tracking file, both site-coordinate
files, the block-group model input, and block-group population centroids for Wisconsin and
the four neighbouring states.

Every output directory built from them gets a `SYNTHETIC_DO_NOT_REPORT` marker, and a test
asserts it is there. **No number from these fixtures may appear in a manuscript.**

The structure of the real study is reproduced where the pipeline asserts on it, because
otherwise the tests would not reach the code those asserts guard:

- 36 sites — 25 Marshfield Clinic, 7 parks, 4 community boxes — all with at least 10 kits.
- The five site names the tracking file spells differently, so the crosswalk is exercised.
- MMC-Dickinson placed in Iron Mountain, Michigan, so the border-site handling runs.
- Approximate real positions for the sites forming the three multi-site distribution areas
  (`Wausau–Mosinee–Mead`, `Eau Claire–Chippewa Falls`, `Wisconsin Rapids`), because
  `kit_volume_models.py` hard-codes their membership and asserts on it. `fixtures.py`
  re-runs the single-linkage clustering itself and fails with a clear message if the
  geography does not form those areas, rather than letting the pipeline fail 150 lines in.

Coordinates elsewhere, populations and all counts are random. Counts are drawn large enough
and with enough overdispersion for `glm.nb` to estimate theta: in a near-Poisson limit
`theta.ml` diverges and the R step aborts.

## Known gaps

- **`map_kit_access.py` is not covered.** It needs TIGER/cartographic boundary shapefiles,
  which are public but large; the fixtures do not synthesise them.
- **The habitat pipeline is not covered.** `habitat_prep.py` reads an NLCD GeoTIFF and a
  PAD-US layer; synthesising a raster faithful enough to exercise it was out of scope here.
- **The chain to `bg_model_input.csv` is still broken.** `kit_volume_prep.py` reads that
  file as an input, but no script in this repository builds it from the submissions
  workbook, so a reader cannot get from the raw data to the model input. See the note in
  the top-level README.
- **A single non-converging model discards all seventeen.** The R step fits them in a loop
  with no `tryCatch`, so one `glm.nb` convergence failure loses the models that did fit,
  and the Python wrapper captures R's output without printing it on failure, so the user
  sees only a Python traceback. Both are worth fixing; neither changes any result.
