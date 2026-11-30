# Run Analyses.R (by Alessandro Bogani, github.com/aleBogani) outside RStudio, unchanged except for its set-up block.
#
# Analyses.R installs and loads its packages and sets the working directory with rstudioapi; here
# the packages are loaded directly and the working directory is this folder. rio::import is
# replaced by read.csv (same values; demographics files are ';'-separated). If the demographics
# files (not published) are missing, the two demographics blocks are skipped. glmer() is the retry
# wrapper of ../common/glmer_retry.R: this lme4 build sometimes stops a fit with "Downdated VtV is
# not positive definite" and completes it when rerun on the same data (see ../README.md).
#
# Usage, from the repo root, after 01_export_data.py:
#   $RSCRIPT paper_figures/analyses_R/run.R > paper_figures/analyses_R/Analyses_output.txt 2>&1
# The paper's numbers need lme4 1.1-35.5 and emmeans 1.10.4: see ../README.md.
args <- commandArgs(trailingOnly = FALSE)
here <- dirname(normalizePath(sub("^--file=", "", grep("^--file=", args, value = TRUE))))
setwd(here)
suppressPackageStartupMessages({
  library(dplyr); library(tidyr); library(gmodels); library(lme4); library(car); library(emmeans)
  library(ordinal); library(effectsize)
})
cat("R", R.version$major, ".", R.version$minor, " lme4 ", as.character(packageVersion("lme4")),
    " emmeans ", as.character(packageVersion("emmeans")), " Matrix ",
    as.character(packageVersion("Matrix")), "\n", sep = "")
if (packageVersion("lme4") != "1.1.35.5" || packageVersion("emmeans") != "1.10.4")
  warning("not the paper's versions (lme4 1.1-35.5, emmeans 1.10.4): some P values will differ")

source(file.path(here, "..", "common", "glmer_retry.R"))
import <- function(f) {
  if (grepl("^demographics", basename(f))) read.csv(f, sep = ";", check.names = FALSE) else read.csv(f)
}
src <- readLines("Analyses.R")
a <- grep("^# Detach and unload packages", src); b <- grep("^# Set seed to ensure replicability", src)
src <- c(src[seq_len(a - 1)], src[b:length(src)])
src <- sub("^(rm|remove)\\(list ?= ?ls\\(\\)\\)", "rm(list = setdiff(ls(), c('import', 'glmer')))", src)  # keep the stand-ins
if (!file.exists("demographicsEmail.csv")) {
  src <- src[!grepl("^demographics(Email|Image) <- import", src)]
  starts <- grep("^# Demographics", src); ends <- grep("^# Previous experience with AI", src)
  drop <- unlist(Map(function(s, e) s:(e - 1), starts, ends))
  src <- src[-drop]
  cat("demographics files not found: demographics blocks skipped\n")
}
tmp <- tempfile(fileext = ".R"); writeLines(src, tmp)
options(width = 200)
source(tmp, echo = TRUE, print.eval = TRUE, max.deparse.length = 300)
