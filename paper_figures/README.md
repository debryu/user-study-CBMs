# Paper figures and statistics

Everything needed to reproduce the paper's figures and statistics from the published participant
data, in Python and R. **All statistical results reported in the paper come from R** (lme4
1.1-35.5 and emmeans 1.10.4; see "R and package versions" below). Python prepares the data, draws
the figures and recomputes, as an independent check, every number that is not from a mixed model.

There are two R code bases, and they give the same results:

| | what | language |
|---|---|---|
| `fig_*/`, `sm_*/` | one folder per figure or SM table: data export, statistics, plot | Python + R |
| `analyses_R/` | the complete analysis script by Alessandro Bogani ([@aleBogani](https://github.com/aleBogani)), `Analyses.R`, unchanged, plus his sensitivity power analyses | R |

`analyses_R/Analyses.R`, written by Alessandro Bogani, is the analysis the paper's statistics come from. It also covers what the
figure folders do not: sample characteristics, the five-configuration accuracy analysis (the four
conditions plus "Team", the IC trials scored by the model's label after the participant's edits,
with a random intercept per trial for the paired IC and Team outcomes), confidence (ordinal mixed
models) and trust (Kruskal-Wallis). The figure folders re-implement its models one by one (same formulas, contrasts,
optimizers and corrections) and add the analyses introduced in the revision (agreement with the
original prediction, concept-level edits, the skill radar). On every test the two share, they
agree to every printed digit (checked 2026-11-30 with the versions below). The current
`Analyses.R` is the version of 2026-12-14, which adds the five-configuration analysis; run with
the versions below, it reproduces the statistics of the revised manuscript and Supplementary
Materials.

## Data

Both code bases read the published datasets on the Hugging Face Hub, so no local data is needed:
`NWeak/CBM-user-study-emails` and `NWeak/CBM-user-study-cub`, configs `clean_long` (one row per
trial), `clean_wide` (one row per participant) and, for the exclusion analysis, `full`. The
`clean_long` configs equal, cell by cell and in the same row order, the files of the collaborators'
final analysis (`dataEmail_Long.csv`, `dataImage_Long.csv`). Maintainers with the Drive exports can
set `PAPER_DATA=drive` instead (see `common/data.py`); the results are the same.

Not published: the demographics files (`demographicsEmail.csv`, `demographicsImage.csv`), so the
sample-characteristics block of `Analyses.R` runs only where they are available.

## Figure folders

Each folder rebuilds its figure with a single `./run.sh`:

| step | language | does |
|---|---|---|
| `01_export_data.py` | Python | trial-level data for R → `data/` (gitignored: participant-level rows) |
| `0x_*.R` | R | every statistical test → `results/*.csv` (tracked) |
| `0x_plot.py` | Python | the figure from `results/` → `fig_*.pdf` / `.png` (tracked) |

The plots read their numbers from `results/`, never from values typed into the code.

`common/` is shared by all figures:

- `data.py`: loads both studies, and is the single place for the definitions every figure uses
  (label after edits, what counts as an edited trial, the email 751 and 268 corrections). Read its
  docstring before changing anything.
- `export.py`: writes the data the R scripts read, with the collaborators' column names
  (trial level like `dataEmail_Long`, concept level like `dataEmail_Interventions`).
- `glmer_retry.R`: retries a GLMM fit that stops with an error (see below).
- `style.py`: Nature Portfolio sizes (183 mm wide, 5-7 pt text), arm colours, P value format.

## The analysis by Alessandro Bogani (`analyses_R/`)

The R scripts in this folder are by Alessandro Bogani
([@aleBogani](https://github.com/aleBogani)) and are included unchanged; see
[`AUTHORS.md`](../AUTHORS.md).

```bash
uv run python paper_figures/analyses_R/01_export_data.py     # the CSVs Analyses.R reads, from the Hub
$RSCRIPT paper_figures/analyses_R/run.R > paper_figures/analyses_R/Analyses_output.txt 2>&1
```

`run.R` runs `Analyses.R` outside RStudio. It replaces only the script's set-up block (package
installation, `rstudioapi::setwd`) with plain `library()` calls, reads the CSVs with `read.csv`
instead of `rio::import`, uses the retry wrapper for `glmer`, and skips the demographics block when
those files are missing. `Analyses.R` itself also runs as is in RStudio, with the CSVs next to it.
Besides lme4 and emmeans it needs dplyr, tidyr, gmodels, car, ordinal and effectsize.
`sessionInfo_collaborators.txt` is the environment the co-authors ran it in for the paper, and
`sessionInfo_verification.txt` the one used to check it here.
`SensitivityPowerAnalysis_{Email,Image}.R` are the sensitivity power analyses (simulation with
simr; slow), also unchanged.

## Requirements

- Python: the repo's `uv` environment.
- R with lme4 1.1-35.5 and emmeans 1.10.4, plus dplyr, readr and tibble (and, for `analyses_R/`,
  the packages listed above). Read the next section before installing R packages: other lme4
  versions give different P values.

## R and package versions: read before running the statistics

The paper's mixed models were fitted with **lme4 1.1-35.5** and **emmeans 1.10.4** (stated in the
Methods). Use exactly these versions to reproduce the published numbers.

**Why it matters.** Several of the paper's GLMMs are singular fits: the participant random
intercept is estimated at zero (for example inappropriate agreement, agreement with the original
prediction, the trial-type models and the concept-edit models). For singular fits, lme4 2.x
computes the standard errors differently from lme4 1.1. The estimates and odds ratios are the same
to every printed digit, but the standard errors, z values, confidence intervals and P values
change. For example, Study 1 inappropriate agreement, IC vs LO, gives P = .393 with lme4 1.1-35.5
and P = .382 with lme4 2.0.6. Non-singular models agree across versions. If your numbers differ
from the paper only in the third decimal of some P values, check `packageVersion("lme4")` first.

**How to get these versions.** `environment-r.yml` builds a conda environment with R 4.4.3 and
the matching Matrix, then installs lme4 1.1-35.5 and emmeans 1.10.4 from the CRAN archive (the
instructions are at the top of the file). conda-forge's prebuilt lme4 1.1-35.5 crashes with the
Matrix version it installs, which is why lme4 is built from source. Then point the scripts at it:
`export RSCRIPT=~/miniconda3/envs/usty-r-lme4-1.1/bin/Rscript` (otherwise `run.sh` uses `Rscript`
from the PATH). Check the versions with
`$RSCRIPT -e 'packageVersion("lme4"); packageVersion("emmeans")'`.

**Known instability of this lme4 build.** Built from source, lme4 1.1-35.5 sometimes stops a fit
with "Downdated VtV is not positive definite", and the same fit on the same data completes when
rerun. Every completed fit gives the same estimates, so `common/glmer_retry.R` retries a failed fit
(up to 25 times) and still stops if it keeps failing. The scripts also follow the collaborators'
`Analyses_5.R` set-up (data read with `read.csv` as a plain data.frame, IDs as read, alphabetical
condition levels), which makes the failure rarer. One fit never converges: in the emails
trial-type model, the z value of the "correct, not edited" category varies between runs; its
Bonferroni-corrected P is 1.000 in every run, and the paper reports the run that matches the
collaborators' (z = 0.590).

To install the extra packages of `analyses_R/` without touching lme4, Matrix or emmeans, install
them into a separate library from a CRAN snapshot of the same period, with the environment's
compilers on the PATH:

```bash
export PATH=~/miniconda3/envs/usty-r-lme4-1.1/bin:$PATH
mkdir -p ~/R/analyses-lib && export R_LIBS=~/R/analyses-lib
Rscript -e 'options(repos = c(CRAN = "https://packagemanager.posit.co/cran/2024-09-01"))
  install.packages(c("tidyr", "car", "effectsize", "ordinal", "gmodels"), lib = Sys.getenv("R_LIBS"))'
```

**The environment behind the paper.** The co-authors ran `analyses_R/Analyses.R` with R 4.4.1 on
macOS (Apple Silicon, Accelerate BLAS), lme4 1.1-35.5, emmeans 1.10.4 and Matrix 1.7-0; the full
`sessionInfo()` is in `analyses_R/sessionInfo_collaborators.txt`. The environment above differs in
R (4.4.3), Matrix (1.7-2), BLAS (netlib) and platform (Linux), and still reproduces every printed
number; `analyses_R/sessionInfo_verification.txt` lists it. What has to match is lme4 and emmeans.

## Checks

`uv run python paper_figures/check_python_vs_r.py`, after the figures' `run.sh`, recomputes in
Python every number in `results/` that is not from a mixed model and compares it with R's
(currently 444 numbers, 0 differ). These are the descriptives and the t tests. The mixed models
are R only: Python has no implementation that matches lme4's, and the paper reports R's.

## Figures

### `fig_agreement/`

- **a,b** Overall agreement with the label shown, by arm (LO, NIC, IC).
- **c,d** Appropriate agreement (label right) and inappropriate agreement (label wrong).
- **e,f** Participants' accuracy in IC vs NIC on the same items, by trial type.

Statistics:

- a-d (`02_agreement_glmm.R`): per-participant agreement (descriptives); IC is scored against the
  label after edits. Logistic GLMM per measure with random intercepts for participants and items,
  pairwise odds ratios, Bonferroni x3.
- e,f (`03_stimtypes_glmm.R`): the `analyseStimTypes()` block of the collaborators'
  `Analyses_Final.R`, unchanged. A GLMM of IC vs NIC per trial type, with random intercepts for
  participant and item, Bonferroni x6. Bars are trial-level accuracy ± 1 SE.
- Shown in the figure: Bonferroni P where < .05. A P from a fit with convergence warnings is
  left out (emails, "Not edited: correct label").

### `fig_accuracy/`

- **a,b** Participants' classification accuracy in the four support conditions (NS, LO, NIC,
  IC). Bars show the mean of per-participant accuracy ± 1 SE. The dashed line is the model's
  accuracy on the same trials.

Statistics (`02_accuracy_glmm.R`, the HUMAN ACCURACY section of `Analyses_Final.R`):

- Between arms: a GLMM with random intercepts for participant and item, and `contr.sum(4)/2`
  coding. Omnibus test: Wald χ², the same test as `car::Anova(type = "III")`. Pairwise odds
  ratios from `emmeans`, Bonferroni x6; the figure shows those with P < .05.
- Participants vs model, per arm: paired t test, Bonferroni x4, with Cohen's d for paired
  data. These are in `results/`, not in the figure.

### `fig_interventions/`

- **a,b** How often IC participants edited each concept, split by whether the model's
  detection of that concept was wrong or right. Shown per concept and over all concepts;
  bars are the share of trial x concept cells clicked at least once, ± 1 SE.

Statistics (`02_interventions_glmm.R`, "Type of interventions performed" in `Analyses_Final.R`):

- A GLMM of clicked ~ model concept right/wrong, with random intercepts for participant, item
  and concept. The figure shows the odds ratio of editing a wrongly vs a rightly detected
  concept.
- Concept coding as in `Analyses_Final.R`: present if `Detected >= 0`, right if equal to `GT`.

### `fig_concept_edits/` (Supplementary Materials)

- **a,b** Agreement with a wrong label. IC is shown twice: against the original label (what LO
  and NIC participants also saw) and against the label after the participant's own edits (the
  definition used in `fig_agreement`). Shows that the higher IC value comes from scoring IC
  against a label that includes the participant's edits.
- **c,d** Share of concepts IC participants flipped (odd number of clicks), by whether the
  model's concept was wrong and by whether flipping it would change or reinforce the original
  label. The direction is fixed before the participant acts, so it does not depend on their
  answer. Within both directions wrong concepts are flipped far more often, so edits follow the
  concepts rather than a class the participant wanted.

Statistics (`02_glmm.R`): a,b GLMM over LO, NIC, IC (original label) with random intercepts for
participant and item, Bonferroni x3; paired t test IC original vs after edits. c,d GLMM flipped ~
concept wrong within each direction, random intercepts for participant, item and concept,
Bonferroni x2.

## `sm_tables/`

`sm_tables.R` prints the numbers of the SM "Tables of statistical analyses results" (interventions,
model accuracy, participants vs model, participants' accuracy, agreement), from the same data as
the figures. Run the figures' `run.sh` first. Confidence and trust are not covered.

### Added for the second revision (SM)

- `fig_accuracy/04_equivalence.R`: differences in participant-level accuracy (pp) with 95% CIs
  and TOST equivalence tests against +-5 pp (SM Table S16).
- `fig_synergy/`: IC model accuracy before and after edits vs IC participants on the same trials,
  paired t tests, Bonferroni x3 (SM Fig. S5).
- `sm_exclusions/`: Study 2 accuracy analyses on all 551 completers, kept and excluded, from the
  raw export (SM Table S17).

Email 268: `common/data.py` adds back its NS and LO trials (dropped from dataLongClean.csv), as
stated in the paper. With them, Study 1 reproduces the co-authors' R results exactly.
