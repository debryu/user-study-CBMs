# Numbers for the SM "Tables of statistical analyses results", from the same data as the figures
# (run the figures' run.sh first: it writes ../fig_*/data/). Conventions as stated in the SM:
# predictors sum coded with contr.sum/2 (levels in alphabetical order, so the coefficients are
# IC, LO, NIC against the grand mean), omnibus Type III Wald chi2, pairwise odds ratios with
# Bonferroni-adjusted P and simultaneous 95% CIs; Cohen's d (paired) with CI d +- 1.96 sqrt(1/n + d^2/2n).
# Prints the tables; writes nothing.
suppressMessages({library(lme4); library(emmeans); library(dplyr); library(readr)})
here <- if (interactive()) "." else dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "..", "common", "glmer_retry.R"))
short <- c(NoSupport = "NS", LabelOnly = "LO", NonInteractiveConcepts = "NIC", InteractiveConcepts = "IC")
ctl <- glmerControl(optimizer = "bobyqa")
f2 <- function(x) formatC(x, format = "f", digits = 2)
fp <- function(p) ifelse(p < .001, "< .001", sub("^0", "", formatC(p, format = "f", digits = 3)))
coefs <- function(g, k) {
  b <- fixef(g); se <- sqrt(diag(as.matrix(vcov(g)))); z <- b / se
  nm <- c("Intercept", paste("AI-support condition:", k))
  for (i in seq_along(nm)) cat(sprintf("  %-34s b %s [%s, %s] z %.3f p %s\n", nm[i], f2(b[i]),
      f2(b[i] - 1.96 * se[i]), f2(b[i] + 1.96 * se[i]), z[i], fp(2 * pnorm(-abs(z[i])))))
  j <- 2:length(b); w <- as.numeric(t(b[j]) %*% solve(as.matrix(vcov(g))[j, j]) %*% b[j])
  cat(sprintf("  omnibus chi2(%d) = %.2f, p %s%s\n", length(j), w, fp(pchisq(w, length(j), lower.tail = FALSE)),
              if (isSingular(g)) "   [singular fit]" else ""))
}
prs <- function(g) {
  s <- as.data.frame(summary(pairs(emmeans(g, ~cond, type = "response"), adjust = "bonferroni"),
                             infer = c(TRUE, TRUE), adjust = "bonferroni"))
  for (i in seq_len(nrow(s))) cat(sprintf("  %-10s OR %.3f [%.3f, %.3f] z %.3f p %s\n", s$contrast[i],
      s$odds.ratio[i], s$asymp.LCL[i], s$asymp.UCL[i], s$z.ratio[i], fp(s$p.value[i])))
}
dz <- function(x, lab, adj = 1) {
  tt <- t.test(x, mu = 0); n <- length(x); d <- mean(x) / sd(x); h <- 1.96 * sqrt(1 / n + d^2 / (2 * n))
  cat(sprintf("  %-4s t %.2f df %d p %s d %.2f [%.2f, %.2f]\n", lab, tt$statistic, n - 1,
              fp(min(1, adj * tt$p.value)), d, d - h, d + h))
}
for (study in c("emails", "birds")) {
  cat("\n================", study, "\n")
  d <- read.csv(file.path(here, "..", "fig_accuracy", "data", paste0(study, ".csv"))) |>
    mutate(cond = factor(short[ExperimentalCondition], levels = c("IC", "LO", "NIC", "NS")))
  C <- read.csv(file.path(here, "..", "fig_interventions", "data", paste0(study, "_concepts.csv"))) |>
    mutate(acc = factor(ModelConceptDetectionCorrect))
  contrasts(C$acc) <- contr.sum(2) / 2
  cat("-- Interventions\n")
  g <- glmer(Clicks_Binary ~ acc + (1 | ID) + (1 | StimID) + (1 | Concept), data = C, family = binomial, control = ctl)
  b <- fixef(g); se <- sqrt(diag(as.matrix(vcov(g))))
  for (i in 1:2) cat(sprintf("  %-34s b %s [%s, %s] z %.2f p %s\n", c("Intercept", "Model concept-detection accuracy")[i],
      f2(b[i]), f2(b[i] - 1.96 * se[i]), f2(b[i] + 1.96 * se[i]), b[i] / se[i], fp(2 * pnorm(-abs(b[i] / se[i])))))
  cat("-- Model accuracy, original - final (IC)\n")
  P <- d |> filter(cond == "IC") |> group_by(ID) |> summarise(o = mean(ModelAnswerCorrect), f = mean(ModelAnswerCorrect_Revised))
  dz(P$o - P$f, "IC")
  cat("-- Participants vs model (model - participant), Bonferroni x4\n")
  P <- d |> group_by(ID, cond) |> summarise(x = mean(ModelAnswerCorrect) - mean(ParticipantAnswerCorrect), .groups = "drop")
  for (a in c("NS", "LO", "NIC", "IC")) dz(P$x[P$cond == a], a, adj = 4)
  cat("-- Participants' accuracy GLMM\n")
  contrasts(d$cond) <- contr.sum(4) / 2
  g <- glmer(ParticipantAnswerCorrect ~ cond + (1 | ID) + (1 | StimID), data = d, family = binomial, control = ctl)
  coefs(g, levels(d$cond)[1:3]); prs(g)
  for (def in c("original", "final")) {
    A <- d |> filter(cond != "NS") |> droplevels()
    A <- if (def == "original") mutate(A, lab = ModelAnswer, ok = ModelAnswerCorrect) else
      mutate(A, lab = ModelAnswer_Revised, ok = ModelAnswerCorrect_Revised)
    A <- mutate(A, agree = as.integer(ParticipantAnswer == lab))
    contrasts(A$cond) <- contr.sum(3) / 2
    for (m in c("overall", "appropriate", "inappropriate")) {
      cat("-- Agreement (", def, " label): ", m, "\n", sep = "")
      x <- switch(m, overall = A, appropriate = filter(A, ok == 1), inappropriate = filter(A, ok == 0))
      g <- glmer(agree ~ cond + (1 | ID) + (1 | StimID), data = x, family = binomial, control = ctl)
      coefs(g, levels(A$cond)[1:2]); prs(g)
    }
  }
}
