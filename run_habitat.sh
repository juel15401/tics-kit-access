#!/usr/bin/env bash
# Reproduce the habitat / forest-type analysis.
set -euo pipefail
cd "$(dirname "$0")"
source ./config.sh
KV="$OUT/kit_volume"; HD="$OUT/habitat"; mkdir -p "$HD" "$FIGURES_DIR"

"$PYTHON" -I habitat/habitat_prep.py \
  "$TICS_XLSX" "$NLCD_TIF" "$NLCD_EXTENT" "$CB_BG55_SHP" "$PADUS_GEOJSON" \
  "$DHC_BG_CSV" "$DHC_BLOCK_CSV" "$BLOCK_SHP" "$HD"

"$PYTHON" -I habitat/habitat_models.py "$KV" "$HD" "$TOURISM_CSV"

"$PYTHON" -I habitat/plot_habitat.py \
  "$HD" "$CB_BG55_SHP" "$CB_STATE_SHP" "$CB_COUNTY_SHP" "$PADUS_GEOJSON" "$FIGURES_DIR/fig_habitat"

echo "Done. Habitat outputs: $HD ; figures: $FIGURES_DIR"
