# Participants' classification accuracy across the four support conditions, per study.
# Mirrors the HUMAN ACCURACY section of the collaborators' Analyses_Final.R:
#   descriptives  per-participant accuracy (participant, and the model on the same trials) by arm
#   human vs model per arm: paired t test, Bonferroni x4; Cohen's d for paired data (mean of the
#                 differences / SD of the differences)
#   between arms  glmer(ParticipantAnswerCorrect ~ condition + (1 | ID) + (1 | StimID)),
#                 contr.sum(4)/2, bobyqa; omnibus Wald chi2 on the condition terms (= car::Anova
#                 type III); pairwise odds ratios with emmeans(type = "response"), Bonferroni x6.
# Writes results/accuracy_summary.csv, accuracy_vs_model.csv, accuracy_omnibus.csv,
# accuracy_pairs.csv.
suppressMessages({library(lme4); library(emmeans); library(dplyr); library(readr); library(tibble)})
here <- if (interactive()) "." else dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "..", "common", "glmer_retry.R"))
lv <- c("NoSupport", "LabelOnly", "NonInteractiveConcepts", "InteractiveConcepts")
short <- c(NoSupport = "NS", LabelOnly = "LO", NonInteractiveConcepts = "NIC", InteractiveConcepts = "IC")
summ <- list(); vsm <- list(); omni <- list(); pairs <- list()
for (study in c("emails", "birds")) {
  d <- read.csv(file.path(here, "data", paste0(study, ".csv"))) |>
    mutate(ExperimentalCondition = factor(ExperimentalCondition, levels = lv))
  P <- d |> group_by(ID, ExperimentalCondition) |>
    summarise(Model = mean(ModelAnswerCorrect == 1), Participant = mean(ParticipantAnswerCorrect == 1),
              k = n(), .groups = "drop")
  summ[[study]] <- P |> group_by(ExperimentalCondition) |> summarise(
    Mean = 100 * mean(Participant), SD = 100 * sd(Participant), SE = 100 * sd(Participant) / sqrt(n()),
    ModelSE = 100 * sd(Model) / sqrt(n()), Model = 100 * mean(Model), N = n(), Trials = sum(k)) |>
    mutate(Study = study, Condition = short[as.character(ExperimentalCondition)], .before = 1) |>
    select(-ExperimentalCondition)
  v <- lapply(lv, function(a) {
    x <- P |> filter(ExperimentalCondition == a)
    tt <- t.test(x$Model, x$Participant, paired = TRUE)
    dd <- x$Model - x$Participant
    tibble(Study = study, Condition = short[[a]], Diff = 100 * mean(dd), t = unname(tt$statistic),
           df = unname(tt$parameter), p_raw = tt$p.value, d_paired = mean(dd) / sd(dd))
  })
  vsm[[study]] <- bind_rows(v) |> mutate(p_Bonferroni = p.adjust(p_raw, "bonferroni"))

  # fit as the collaborators do (Analyses_5.R): alphabetical condition levels, IDs as read
  d$ExperimentalCondition <- factor(as.character(d$ExperimentalCondition), levels = c("InteractiveConcepts", "LabelOnly", "NonInteractiveConcepts", "NoSupport"))
  contrasts(d$ExperimentalCondition) <- contr.sum(4) / 2
  m <- glmer(ParticipantAnswerCorrect ~ ExperimentalCondition + (1 | ID) + (1 | StimID), data = d,
             family = binomial(link = "logit"), control = glmerControl(optimizer = "bobyqa"), nAGQ = 1)
  b <- fixef(m)[2:4]; V <- as.matrix(vcov(m))[2:4, 2:4]
  chi <- as.numeric(t(b) %*% solve(V) %*% b)
  omni[[study]] <- tibble(Study = study, Chisq = chi, df = 3, p = pchisq(chi, 3, lower.tail = FALSE),
                          Singular = isSingular(m))
  em <- emmeans(m, pairwise ~ ExperimentalCondition, type = "response", adjust = "bonferroni")
  s <- as.data.frame(summary(em$contrasts, infer = c(TRUE, TRUE), type = "response", level = 0.95,
                             adjust = "bonferroni"))
  ab <- do.call(rbind, strsplit(as.character(s$contrast), " / "))
  pairs[[study]] <- tibble(Study = study, A = short[ab[, 1]], B = short[ab[, 2]], OR = s$odds.ratio,
                           CI_low = s$asymp.LCL, CI_high = s$asymp.UCL, z = s$z.ratio,
                           p_Bonferroni = s$p.value)
}
dir.create(file.path(here, "results"), showWarnings = FALSE)
write_csv(bind_rows(summ), file.path(here, "results", "accuracy_summary.csv"))
write_csv(bind_rows(vsm), file.path(here, "results", "accuracy_vs_model.csv"))
write_csv(bind_rows(omni), file.path(here, "results", "accuracy_omnibus.csv"))
write_csv(bind_rows(pairs), file.path(here, "results", "accuracy_pairs.csv"))
f <- function(x) as.data.frame(mutate(x, across(where(is.numeric), ~ signif(.x, 3))))
print(f(bind_rows(summ))); print(f(bind_rows(vsm))); print(f(bind_rows(omni))); print(f(bind_rows(pairs)))
