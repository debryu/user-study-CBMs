#!/usr/bin/env bash
# Rebuild the agreement figure from the raw data. Run from anywhere; needs uv (Python) and R with
# lme4, emmeans, dplyr, readr, tibble (see ../README.md). RSCRIPT overrides the R binary.
set -euo pipefail
cd "$(dirname "$0")"
RSCRIPT=${RSCRIPT:-Rscript}
uv run python 01_export_data.py
"$RSCRIPT" 02_agreement_glmm.R
"$RSCRIPT" 03_stimtypes_glmm.R
uv run python 04_plot.py
uv run python 05_delta_bootstrap.py   # e,f as item-matched IC - NIC differences (bootstrap)
uv run python 06_plot_delta.py        # -> fig_agreement_delta.{pdf,png}
uv run python 07_plot_original.py      # SM: agreement with the original prediction
