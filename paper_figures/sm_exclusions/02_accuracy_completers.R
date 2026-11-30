# Exclusion sensitivity, Study 2 (SM): the analyses of participants' accuracy (as in
# ../fig_accuracy/02_accuracy_glmm.R) on ALL participants who completed the study, kept and excluded.
# Writes results/completers_summary.csv, completers_pairs.csv, completers_vs_model.csv.
suppressMessages({library(lme4); library(emmeans); library(dplyr); library(readr); library(tibble)})
here <- if (interactive()) "." else dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "..", "common", "glmer_retry.R"))
lv <- c("NoSupport", "LabelOnly", "NonInteractiveConcepts", "InteractiveConcepts")
short <- c(NoSupport = "NS", LabelOnly = "LO", NonInteractiveConcepts = "NIC", InteractiveConcepts = "IC")
d <- read.csv(file.path(here, "data", "birds_completers.csv")) |>
  mutate(ExperimentalCondition = factor(ExperimentalCondition, levels = c("InteractiveConcepts", "LabelOnly", "NonInteractiveConcepts", "NoSupport")))
P <- d |> group_by(ID, ExperimentalCondition, Kept) |>
  summarise(m = mean(ModelAnswerCorrect), h = mean(ParticipantAnswerCorrect), .groups = "drop")
summ <- P |> group_by(ExperimentalCondition) |> summarise(
  N = n(), Excluded = sum(Kept == 0), Mean = 100 * mean(h), SD = 100 * sd(h),
  MeanKept = 100 * mean(h[Kept == 1]), MeanExcluded = 100 * mean(h[Kept == 0]), Model = 100 * mean(m)) |>
  mutate(Condition = short[as.character(ExperimentalCondition)], .before = 1) |> select(-ExperimentalCondition)
vsm <- bind_rows(lapply(lv, function(a) { x <- P |> filter(ExperimentalCondition == a)
  tt <- t.test(x$m, x$h, paired = TRUE); dd <- x$m - x$h
  tibble(Condition = short[[a]], Diff = 100 * mean(dd), t = unname(tt$statistic), df = unname(tt$parameter),
         p_raw = tt$p.value, d_paired = mean(dd) / sd(dd)) })) |> mutate(p_Bonferroni = pmin(1, 4 * p_raw))
contrasts(d$ExperimentalCondition) <- contr.sum(4) / 2
g <- glmer(ParticipantAnswerCorrect ~ ExperimentalCondition + (1 | ID) + (1 | StimID), data = d,
           family = binomial, control = glmerControl(optimizer = "bobyqa"))
b <- fixef(g)[2:4]; V <- as.matrix(vcov(g))[2:4, 2:4]; chi <- as.numeric(t(b) %*% solve(V) %*% b)
s <- as.data.frame(summary(pairs(emmeans(g, ~ExperimentalCondition, type = "response"), adjust = "bonferroni"),
                           infer = c(TRUE, TRUE), adjust = "bonferroni"))
ab <- do.call(rbind, strsplit(as.character(s$contrast), " / "))
pr <- tibble(A = short[ab[, 1]], B = short[ab[, 2]], OR = s$odds.ratio, CI_low = s$asymp.LCL, CI_high = s$asymp.UCL,
             z = s$z.ratio, p_Bonferroni = s$p.value, Chisq = chi, p_omnibus = pchisq(chi, 3, lower.tail = FALSE),
             Singular = isSingular(g))
dir.create(file.path(here, "results"), showWarnings = FALSE)
write_csv(summ, file.path(here, "results", "completers_summary.csv"))
write_csv(pr, file.path(here, "results", "completers_pairs.csv"))
write_csv(vsm, file.path(here, "results", "completers_vs_model.csv"))
f <- function(x) as.data.frame(mutate(x, across(where(is.numeric), ~ signif(.x, 3))))
print(f(summ)); print(f(pr)); print(f(vsm))
