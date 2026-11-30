# Participants' interventions on the concepts (IC arm), per study: how often a concept is clicked
# when the model's concept detection is wrong vs right. Mirrors the "Type of interventions
# performed" section of the collaborators' Analyses_Final.R:
#   descriptives  share of (trial x concept) cells clicked at least once, per concept and overall,
#                 with the binomial SE over cells
#   test          glmer(Clicks_Binary ~ ModelConceptDetectionCorrect + (1 | ID) + (1 | StimID) +
#                 (1 | Concept)), contr.sum(2)/2, bobyqa; reported as the odds ratio of clicking a
#                 concept the model got wrong vs one it got right, Wald 95% CI.
# Writes results/interventions_summary.csv and interventions_glmm.csv.
suppressMessages({library(lme4); library(dplyr); library(readr); library(tibble)})
here <- if (interactive()) "." else dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "..", "common", "glmer_retry.R"))
summ <- list(); tests <- list()
for (study in c("emails", "birds")) {
  d <- read.csv(file.path(here, "data", paste0(study, "_concepts.csv")))   # data.frame, IDs as read: as rio::import in the collaborators' Analyses_5.R
  agg <- function(x) summarise(x, Cells = n(), Clicked = sum(Clicks_Binary),
                               Pct = 100 * mean(Clicks_Binary),
                               SE = 100 * sqrt(mean(Clicks_Binary) * (1 - mean(Clicks_Binary)) / n()),
                               .groups = "drop")
  s <- bind_rows(d |> group_by(Concept, ModelConceptDetectionCorrect) |> agg() |>
                   mutate(Concept = as.character(Concept)),
                 d |> group_by(ModelConceptDetectionCorrect) |> agg() |> mutate(Concept = "All"))
  summ[[study]] <- s |> mutate(Study = study, .before = 1)
  d$ModelConceptDetectionCorrect <- factor(d$ModelConceptDetectionCorrect, levels = c(0, 1))
  contrasts(d$ModelConceptDetectionCorrect) <- contr.sum(2) / 2
  m <- glmer(Clicks_Binary ~ ModelConceptDetectionCorrect + (1 | ID) + (1 | StimID) + (1 | Concept),
             data = d, family = binomial(link = "logit"), control = glmerControl(optimizer = "bobyqa"),
             nAGQ = 1)
  cf <- coef(summary(m))[2, ]   # contr.sum: level 0 (wrong) = +1/2, level 1 (right) = -1/2
  tests[[study]] <- tibble(Study = study, OR_wrong_vs_right = exp(cf["Estimate"]),
                           CI_low = exp(cf["Estimate"] - 1.96 * cf["Std. Error"]),
                           CI_high = exp(cf["Estimate"] + 1.96 * cf["Std. Error"]),
                           z = cf["z value"], p = cf["Pr(>|z|)"], Singular = isSingular(m))
}
dir.create(file.path(here, "results"), showWarnings = FALSE)
write_csv(bind_rows(summ), file.path(here, "results", "interventions_summary.csv"))
write_csv(bind_rows(tests), file.path(here, "results", "interventions_glmm.csv"))
f <- function(x) as.data.frame(mutate(x, across(where(is.numeric), ~ signif(.x, 3))))
print(f(bind_rows(summ))); print(f(bind_rows(tests)))
