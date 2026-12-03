# Copy to config.sh (gitignored) and set the paths to your local data.
# All analysis scripts take file paths as command-line arguments; the run_*.sh
# wrappers read the variables below and pass them through unchanged.

PYTHON="python3"     # a Python 3.11+ interpreter with requirements.txt installed
# Rscript must be on PATH (R 4.3.x with requirements-R.txt installed)

OUT="./out"          # writable working/output directory
FIGURES_DIR="./out/figures"

# ---- RESTRICTED input (NOT distributed; see README > Data availability) ----
# Master TICS submissions workbook: per-submission geolocations + the
# By_block / By_7.5mi_buffer / By_county sheets.
TICS_XLSX="/path/to/TICS_complete_with_locations_YYYY-MM-DD_with_population.xlsx"

# ---- Kit-distribution inputs (from the study team) ----
TRACKING_CSV="/path/to/TICS2025_tracking_data.csv"           # kits sent to each site in 2025
DISTRIBUTION_SITES_CSV="/path/to/distribution_sites.csv"     # clinic site coordinates
NEW_SITE_COORDS_CSV="/path/to/new_site_coordinates.csv"      # park / community-box coordinates
BG_MODEL_INPUT_CSV="/path/to/bg_model_input.csv"             # block-group outcome + covariates

# ---- Public reference data ----
CENSUS_DIR="/path/to/census"   # CenPop2020_Mean_BG{55,26,27,17,19}.txt + TIGER cb_* shapefiles
CB_STATE_SHP="$CENSUS_DIR/cb_2024_us_state_500k.shp"
CB_COUNTY_SHP="$CENSUS_DIR/cb_2024_us_county_500k.shp"
CB_BG55_SHP="$CENSUS_DIR/cb_2024_55_bg_500k.shp"

# ---- Habitat analysis inputs (public) ----
NLCD_TIF="/path/to/nlcd2021_wi_5070.tif"
NLCD_EXTENT="/path/to/wi_extent_5070.txt"
PADUS_GEOJSON="/path/to/padus3_fee_wi.geojson"
DHC_BG_CSV="/path/to/dhc_wi_seasonal_bg.csv"
DHC_BLOCK_CSV="/path/to/dhc_wi_seasonal_block.csv"
BLOCK_SHP="/path/to/tabblock20_55.shp"
TOURISM_CSV="/path/to/wi_tourism_county_2024.csv"
