#!/usr/bin/env bash
# Reproduce the kit-access analysis (figures and model table).
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh
KV="$OUT/kit_volume"; mkdir -p "$KV" "$FIGURES_DIR"

"$PYTHON" -I kit_access/kit_volume_prep.py \
  "$TICS_XLSX" "$TRACKING_CSV" "$DISTRIBUTION_SITES_CSV" "$NEW_SITE_COORDS_CSV" \
  "$BG_MODEL_INPUT_CSV" "$CENSUS_DIR" "$KV"

"$PYTHON" -I kit_access/kit_volume_models.py "$TICS_XLSX" "$KV" "$CENSUS_DIR"

"$PYTHON" -I kit_access/map_kit_access.py \
  "$TICS_XLSX" "$KV" "$CB_STATE_SHP" "$CB_COUNTY_SHP" "$FIGURES_DIR/fig3_kit_access_adjusted_map"

"$PYTHON" -I kit_access/plot_kit_findings.py "$KV" "$FIGURES_DIR/fig4_kit_access_findings"

echo "Done. Model table: $KV/kit_nb.csv ; figures: $FIGURES_DIR"
