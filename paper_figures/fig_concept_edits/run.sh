#!/usr/bin/env bash
# Rebuild the concept-edits figure (SM) from the raw data. Run from anywhere; needs uv (Python) and
# R with lme4, emmeans, dplyr, readr, tibble (see ../README.md). RSCRIPT overrides the R binary.
set -euo pipefail
cd "$(dirname "$0")"
RSCRIPT=${RSCRIPT:-Rscript}
uv run python 01_export_data.py
"$RSCRIPT" 02_glmm.R
uv run python 03_plot.py
