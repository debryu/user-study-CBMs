# Effect sizes and equivalence tests for participants' accuracy (SM).
#   between arms  per-participant accuracy, difference B - A in percentage points (pp) with 95% CI
#                 (Welch two-sample t); all six pairs per study
#   vs the model  per arm, participants minus the model on the same trials, paired, 95% CI
#   equivalence   two one-sided tests (TOST) against +-5 pp: equivalence is claimed when both
#                 one-sided tests reject, P_TOST = max of the two; Bonferroni within the same
#                 families as the main tests (x6 between arms, x4 vs the model). The 90% CI is
#                 given too (it lies within +-5 pp exactly when the uncorrected TOST rejects).
# Writes results/accuracy_equivalence.csv.
suppressMessages({library(dplyr); library(readr); library(tibble)})
here <- if (interactive()) "." else dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
BOUND <- 5
short <- c(NoSupport = "NS", LabelOnly = "LO", NonInteractiveConcepts = "NIC", InteractiveConcepts = "IC")
arms <- c("NS", "LO", "NIC", "IC")
tost <- function(x, y = NULL) {
  if (is.null(y)) {   # paired: x are differences
    lo <- t.test(x, mu = -BOUND, alternative = "greater"); hi <- t.test(x, mu = BOUND, alternative = "less")
    c95 <- t.test(x)$conf.int; c90 <- t.test(x, conf.level = .90)$conf.int; d <- mean(x)
  } else {            # Welch: y - x
    lo <- t.test(y, x, mu = -BOUND, alternative = "greater"); hi <- t.test(y, x, mu = BOUND, alternative = "less")
    c95 <- t.test(y, x)$conf.int; c90 <- t.test(y, x, conf.level = .90)$conf.int; d <- mean(y) - mean(x)
  }
  tibble(Diff = d, CI95_low = c95[1], CI95_high = c95[2], CI90_low = c90[1], CI90_high = c90[2],
         p_TOST = max(lo$p.value, hi$p.value))
}
out <- list()
for (study in c("emails", "birds")) {
  d <- read_csv(file.path(here, "data", paste0(study, ".csv")), show_col_types = FALSE) |>
    mutate(Condition = short[ExperimentalCondition])
  P <- d |> group_by(ID, Condition) |>
    summarise(h = 100 * mean(ParticipantAnswerCorrect), m = 100 * mean(ModelAnswerCorrect), .groups = "drop")
  b <- list()
  for (i in 1:3) for (j in (i + 1):4) b[[length(b) + 1]] <- tost(P$h[P$Condition == arms[i]], P$h[P$Condition == arms[j]]) |>
    mutate(Family = "between arms", A = arms[i], B = arms[j], .before = 1)
  b <- bind_rows(b) |> mutate(p_TOST_Bonferroni = pmin(1, 6 * p_TOST))
  v <- bind_rows(lapply(arms, function(a) { x <- P |> filter(Condition == a)
    tost(x$h - x$m) |> mutate(Family = "vs model", A = "Model", B = a, .before = 1) })) |>
    mutate(p_TOST_Bonferroni = pmin(1, 4 * p_TOST))
  out[[study]] <- bind_rows(b, v) |> mutate(Study = study, .before = 1) |>
    mutate(Equivalent = p_TOST_Bonferroni < .05)
}
dir.create(file.path(here, "results"), showWarnings = FALSE)
write_csv(bind_rows(out), file.path(here, "results", "accuracy_equivalence.csv"))
print(as.data.frame(bind_rows(out) |> mutate(across(where(is.numeric), ~ signif(.x, 3)))))
