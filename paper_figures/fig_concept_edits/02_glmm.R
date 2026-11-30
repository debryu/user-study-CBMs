# Concept-edits figure (SM).
# a,b  inappropriate agreement (agreement with a wrong label), per participant (descriptives):
#      LO, NIC, IC against the ORIGINAL label, and IC against the label after the participant's own
#      edits (the definition of the main agreement figure).
#      LO vs NIC vs IC (original label): glmer(Agree ~ Condition + (1|ID) + (1|StimID)) on trials
#      whose original label is wrong, contr.sum(3)/2, bobyqa; pairwise ORs, Bonferroni x3.
#      IC original vs IC after edits: paired t test over IC participants with wrong labels under
#      both definitions.
# c,d  share of concepts the participant flipped, by whether the model's concept was wrong and by
#      whether flipping it would move the prediction away from the original label (Against) or
#      reinforce it. Within each direction: glmer(Flip ~ Wrong + (1|ID) + (1|StimID) + (1|Concept)),
#      contr.sum(2)/2, bobyqa; OR wrong vs right, Bonferroni x2.
# Writes results/inappropriate_summary.csv, inappropriate_tests.csv, flips_summary.csv, flips_glmm.csv.
suppressMessages({library(lme4); library(emmeans); library(dplyr); library(readr); library(tibble)})
here <- if (interactive()) "." else dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "..", "common", "glmer_retry.R"))
arms <- c(LabelOnly = "LO", NonInteractiveConcepts = "NIC", InteractiveConcepts = "IC")
ctl <- glmerControl(optimizer = "bobyqa")
S <- list(); Tt <- list(); FS <- list(); FG <- list()
for (study in c("emails", "birds")) {
  d <- read.csv(file.path(here, "data", paste0(study, ".csv"))) |>
    filter(ExperimentalCondition %in% names(arms)) |>
    mutate(Condition = factor(arms[ExperimentalCondition], levels = c("IC", "LO", "NIC")))
  orig <- d |> filter(ModelAnswerCorrect == 0) |> mutate(Agree = as.integer(ParticipantAnswer == ModelAnswer))
  edit <- d |> filter(Condition == "IC", ModelAnswerCorrect_Revised == 0) |>
    mutate(Agree = as.integer(ParticipantAnswer == ModelAnswer_Revised))
  po <- orig |> group_by(ID, Condition) |> summarise(y = mean(Agree), k = n(), .groups = "drop")
  pe <- edit |> group_by(ID) |> summarise(y = mean(Agree), k = n())
  sm <- function(x, key, k) tibble(Study = study, Bar = key, Mean = 100 * mean(x), SD = 100 * sd(x),
                                SE = 100 * sd(x) / sqrt(length(x)), N = length(x), Trials = sum(k))
  S[[study]] <- bind_rows(sm(po$y[po$Condition == "LO"], "LO", po$k[po$Condition == "LO"]),
                          sm(po$y[po$Condition == "NIC"], "NIC", po$k[po$Condition == "NIC"]),
                          sm(po$y[po$Condition == "IC"], "IC_original", po$k[po$Condition == "IC"]),
                          sm(pe$y, "IC_edited", pe$k))
  contrasts(orig$Condition) <- contr.sum(3) / 2
  g <- glmer(Agree ~ Condition + (1 | ID) + (1 | StimID), data = orig, family = binomial, control = ctl)
  s <- as.data.frame(summary(pairs(emmeans(g, ~Condition, type = "response"), adjust = "bonferroni"),
                             infer = c(TRUE, TRUE), adjust = "bonferroni"))
  ab <- do.call(rbind, strsplit(as.character(s$contrast), " / "))
  ic_o <- po |> filter(Condition == "IC") |> select(ID, o = y) |> inner_join(pe |> rename(e = y), by = "ID")
  tt <- t.test(ic_o$e, ic_o$o, paired = TRUE)
  Tt[[study]] <- bind_rows(
    tibble(Study = study, A = ab[, 1], B = ab[, 2], Test = "GLMM", Estimate = s$odds.ratio, CI_low = s$asymp.LCL,
           CI_high = s$asymp.UCL, Stat = s$z.ratio, df = NA, p = s$p.value, Singular = isSingular(g)),
    tibble(Study = study, A = "IC_edited", B = "IC_original", Test = "paired t", Estimate = 100 * mean(ic_o$e - ic_o$o),
           CI_low = 100 * tt$conf.int[1], CI_high = 100 * tt$conf.int[2], Stat = unname(tt$statistic),
           df = unname(tt$parameter), p = tt$p.value, Singular = NA))
  fl <- read.csv(file.path(here, "data", paste0(study, "_flips.csv"))) |>
    mutate(W = factor(Wrong, levels = c(1, 0)))
  FS[[study]] <- fl |> group_by(Against, Wrong) |> summarise(Cells = n(), Flipped = sum(Flip), .groups = "drop") |>
    mutate(Study = study, Pct = 100 * Flipped / Cells, SE = 100 * sqrt(Pct / 100 * (1 - Pct / 100) / Cells), .before = 1)
  for (a in c(1, 0)) {
    x <- filter(fl, Against == a)
    contrasts(x$W) <- contr.sum(2) / 2
    g <- glmer(Flip ~ W + (1 | ID) + (1 | StimID) + (1 | Concept), data = x, family = binomial, control = ctl)
    b <- fixef(g)[2]; se <- sqrt(vcov(g)[2, 2])
    FG[[paste(study, a)]] <- tibble(Study = study, Against = a, OR_wrong_vs_right = exp(b),
      CI_low = exp(b - 1.96 * se), CI_high = exp(b + 1.96 * se), z = b / se,
      p_Bonferroni = min(1, 2 * 2 * pnorm(-abs(b / se))), Singular = isSingular(g))
  }
}
dir.create(file.path(here, "results"), showWarnings = FALSE)
write_csv(bind_rows(S), file.path(here, "results", "inappropriate_summary.csv"))
write_csv(bind_rows(Tt), file.path(here, "results", "inappropriate_tests.csv"))
write_csv(bind_rows(FS), file.path(here, "results", "flips_summary.csv"))
write_csv(bind_rows(FG), file.path(here, "results", "flips_glmm.csv"))
f <- function(x) as.data.frame(mutate(x, across(where(is.numeric), ~ signif(.x, 3))))
print(f(bind_rows(S))); print(f(bind_rows(Tt))); print(f(bind_rows(FS))); print(f(bind_rows(FG)))
