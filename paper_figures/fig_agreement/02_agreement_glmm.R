# Panels a-d: agreement with the model's label, per arm (LO, NIC, IC), per study.
#   agreement     = participant's answer equals the model's label. Two definitions (Definition):
#                   final     in IC, the label after the participant's edits (ModelAnswer_Revised; for
#                             LO and NIC it equals ModelAnswer), the label shown when answering;
#                             the main analysis (figure panels a-d)
#                   original  the label the model showed before any edit (ModelAnswer), in all arms;
#                             secondary, reported in the SM
#   measures      : overall (all trials), appropriate (label right), inappropriate (label wrong),
#                   right/wrong judged on the label of the same definition. With two classes,
#                   1 - inappropriate agreement (original) = accuracy on the items the model got wrong
#   descriptives  : per-participant agreement, mean, SD, SE (participants without trials of a kind
#                   are left out of that measure); N = participants, Trials = trials of the measure
#   test          : glmer(Agree ~ Condition + (1 | ID) + (1 | StimID)) on the trials of each
#                   measure, contr.sum(3)/2, bobyqa; pairwise odds ratios with emmeans
#                   (type = "response"), Bonferroni x3 (as in the paper's Methods)
# Writes results/agreement_summary.csv, agreement_pairs.csv.
suppressMessages({library(lme4); library(emmeans); library(dplyr); library(readr); library(tibble)})
here <- if (interactive()) "." else dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "..", "common", "glmer_retry.R"))
arms <- c(LabelOnly = "LO", NonInteractiveConcepts = "NIC", InteractiveConcepts = "IC")
summ <- list(); pairs <- list()
for (study in c("emails", "birds")) for (def in c("original", "final")) {
  d <- read.csv(file.path(here, "data", paste0(study, ".csv"))) |>
    filter(ExperimentalCondition %in% names(arms))
  if (def == "original") d <- mutate(d, Label = ModelAnswer, LabelOK = ModelAnswerCorrect)
  if (def == "final") d <- mutate(d, Label = ModelAnswer_Revised, LabelOK = ModelAnswerCorrect_Revised)
  d <- d |> mutate(Agree = as.integer(ParticipantAnswer == Label),
           Condition = factor(arms[ExperimentalCondition], levels = c("IC", "LO", "NIC")))
  contrasts(d$Condition) <- contr.sum(3) / 2
  for (m in c("overall", "appropriate", "inappropriate")) {
    x <- switch(m, overall = d, appropriate = filter(d, LabelOK == 1), inappropriate = filter(d, LabelOK == 0))
    P <- x |> group_by(ID, Condition) |> summarise(y = mean(Agree), k = n(), .groups = "drop")
    summ[[length(summ) + 1]] <- P |> group_by(Condition) |>
      summarise(Mean = 100 * mean(y), SD = 100 * sd(y), SE = 100 * sd(y) / sqrt(n()), N = n(), Trials = sum(k)) |>
      mutate(Study = study, Definition = def, Measure = m, Condition = as.character(Condition), .before = 1)
    g <- glmer(Agree ~ Condition + (1 | ID) + (1 | StimID), data = x, family = binomial(link = "logit"),
               control = glmerControl(optimizer = "bobyqa"))
    s <- as.data.frame(summary(pairs(emmeans(g, ~Condition, type = "response"), adjust = "bonferroni"),
                               infer = c(TRUE, TRUE), adjust = "bonferroni"))
    ab <- do.call(rbind, strsplit(as.character(s$contrast), " / "))
    pairs[[length(pairs) + 1]] <- tibble(Study = study, Definition = def, Measure = m, A = ab[, 1], B = ab[, 2],
      OR = s$odds.ratio, CI_low = s$asymp.LCL, CI_high = s$asymp.UCL, z = s$z.ratio,
      p_Bonferroni = s$p.value, Singular = isSingular(g))
  }
}
dir.create(file.path(here, "results"), showWarnings = FALSE)
write_csv(bind_rows(summ), file.path(here, "results", "agreement_summary.csv"))
write_csv(bind_rows(pairs), file.path(here, "results", "agreement_pairs.csv"))
f <- function(x) as.data.frame(mutate(x, across(where(is.numeric), ~ signif(.x, 3))))
print(f(bind_rows(summ))); print(f(bind_rows(pairs)))
