#!/usr/bin/env bash
# Exclusion sensitivity analysis for Study 2 (SM). Needs the raw export cub/temp/dataComplete.csv.
set -euo pipefail
cd "$(dirname "$0")"
RSCRIPT=${RSCRIPT:-Rscript}
uv run python 01_export_data.py
"$RSCRIPT" 02_accuracy_completers.R
