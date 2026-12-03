# TICS kit-access and habitat analysis

Analysis code for the study *Ticks and tick-borne diseases in the Upper Midwestern United States: role for citizen science in assessing exposure risk* (Linz et al.), based on the Marshfield Clinic Research Institute Tick Inventory via Citizen Science (TICS) passive surveillance program.

This repository contains **code only**. No participant data are included (see [Data availability](#data-availability)).

## What this code does

**Kit-access analysis** (`kit_access/`) — the manuscript's kit-access map, the block-group models and a summary figure. It measures how unevenly TICS collection kits reached the population and tests whether submissions track kit access:

- Builds a per-block-group measure of **kit access** ("kits per 1,000 residents within reach"): each site's 2025 kits are shared among surrounding residents by an inverse-square distance kernel (great-circle miles, floored at 1 mile), with the demand side including neighboring states so border sites are not over-credited (an enhanced two-step floating catchment approach).
- Fits **negative binomial** models of 2025 submissions per Census block group (offset = log 2020 population; covariates = population density and latitude), with kit access entered as `log2(kits per 1,000)`. Robustness: county fixed effects, a smooth spatial surface, 2024 and pooled years, Marshfield area excluded, border site dropped, and residual spatial autocorrelation (Moran's I).
- Produces effort-standardized collection-site submission rates relative to the population-weighted-median Wisconsin block group.

**Habitat analysis** (`habitat/`) — a separate forest-type / land-cover analysis of submissions (NLCD, protected lands, seasonal population).

Both pipelines are Python drivers that call **R** for the statistical models.

## Repository layout

```
kit_access/
  kit_volume_prep.py       build block-group & per-site kit-access measures
  kit_volume_models.py     negative binomial models + effort-standardized rates (calls R)
  map_kit_access.py        kit-access adjusted map
  plot_kit_findings.py     summary panels
habitat/
  habitat_prep.py          land-cover / habitat measures per block group
  habitat_models.py        habitat models (calls R)
  plot_habitat.py          habitat figures
requirements.txt           Python dependencies (pinned)
requirements-R.txt         R dependencies (pinned)
config.example.sh          where to point the scripts at your local data
run_kit_access.sh          run the kit-access pipeline end to end
run_habitat.sh             run the habitat pipeline end to end
```

## Requirements

- **Python 3.11+** (validated on 3.14.6) — `pip install -r requirements.txt`
- **R 4.3.x** with `MASS`, `mgcv`, `spdep` — `Rscript -e 'install.packages(c("MASS","mgcv","spdep"))'`

Every script takes its inputs as command-line arguments and writes to a directory you choose; nothing is hard-coded.

## How to run

1. Install the Python and R dependencies above.
2. Copy `config.example.sh` to `config.sh` and edit the paths to point at your copies of the inputs (see below). `config.sh` is git-ignored.
3. Run a pipeline:

```bash
./run_kit_access.sh      # figures and the model table
./run_habitat.sh         # habitat / forest-type analysis
```

Or call any script directly; each prints its own usage (`python -I kit_access/kit_volume_prep.py` with no arguments).

## Inputs

| Input | Source | Included here? |
|---|---|---|
| TICS submissions workbook (per-submission geolocations; `By_block`, `By_7.5mi_buffer`, `By_county` sheets) | Study team (restricted) | **No** |
| 2025 kit tracking + collection-site coordinates | Study team | **No** |
| Block-group model input (outcome + covariates) | Derived from the above | **No** |
| 2020 Census block-group population centroids (`CenPop2020_Mean_BG*.txt`) | [US Census Bureau](https://www.census.gov/geographies/reference-files/time-series/geo/centers-population.html) | No (public) |
| TIGER/cartographic boundaries (state, county, block group, block) | [US Census TIGER](https://www.census.gov/geographies/mapping-files/time-series/geo/cartographic-boundary.html) | No (public) |
| NLCD land cover; PAD-US protected lands; county tourism | MRLC / USGS / state | No (public) |

## Outputs

`kit_volume_prep.py` → block-group and per-site kit-access tables. `kit_volume_models.py` → the model table (`kit_nb.csv`), effort-standardized site rates, access quintiles, and distribution-area yields. `map_kit_access.py` / `plot_kit_findings.py` → figures (PNG, SVG, PDF).

## Data availability

TICS data used in the study are available for download at [redcap.link/TICS](https://redcap.link/TICS). The submission locations and kit-tracking records this code reads are not included here, to protect participant privacy. Census, land-cover and public-land inputs are freely available from the sources above.

## Citation

If you use this code, please cite it via `CITATION.cff` and the Zenodo DOI ([10.5281/zenodo.24768682](https://doi.org/10.5281/zenodo.24768682)), together with the associated manuscript.

## License

[MIT](LICENSE) © 2026 Johnny A. Uelmen, Alexandra M. Linz, Jennifer K. Meece.
