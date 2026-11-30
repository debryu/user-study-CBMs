# Synergy figure (SM): in IC, accuracy of the model with the original concepts, of the model with the
# concepts after the participants' edits, and of the participants themselves, on the same trials.
# Per-participant accuracies; paired t tests (Bonferroni x3 per study): edited model vs participants,
# original vs edited model, original model vs participants. Mean difference in percentage points with
# 95% CI and Cohen's d for paired data.
# Writes results/synergy_summary.csv, synergy_tests.csv.
suppressMessages({library(dplyr); library(readr); library(tibble)})
here <- if (interactive()) "." else dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
S <- list(); Tt <- list()
for (study in c("emails", "birds")) {
  P <- read_csv(file.path(here, "data", paste0(study, ".csv")), show_col_types = FALSE) |>
    filter(ExperimentalCondition == "InteractiveConcepts") |> group_by(ID) |>
    summarise(Original = 100 * mean(ModelAnswerCorrect), Edited = 100 * mean(ModelAnswerCorrect_Revised),
              Participants = 100 * mean(ParticipantAnswerCorrect), k = n())
  for (k in c("Original", "Edited", "Participants"))
    S[[length(S) + 1]] <- tibble(Study = study, Bar = k, Mean = mean(P[[k]]), SD = sd(P[[k]]),
                                 SE = sd(P[[k]]) / sqrt(nrow(P)), N = nrow(P), Trials = sum(P$k))
  for (ab in list(c("Edited", "Participants"), c("Original", "Edited"), c("Original", "Participants"))) {
    x <- P[[ab[2]]] - P[[ab[1]]]; tt <- t.test(x)
    Tt[[length(Tt) + 1]] <- tibble(Study = study, A = ab[1], B = ab[2], Diff = mean(x), CI_low = tt$conf.int[1],
      CI_high = tt$conf.int[2], t = unname(tt$statistic), df = unname(tt$parameter), p_raw = tt$p.value,
      p_Bonferroni = min(1, 3 * tt$p.value), d_paired = mean(x) / sd(x))
  }
}
dir.create(file.path(here, "results"), showWarnings = FALSE)
write_csv(bind_rows(S), file.path(here, "results", "synergy_summary.csv"))
write_csv(bind_rows(Tt), file.path(here, "results", "synergy_tests.csv"))
f <- function(x) as.data.frame(mutate(x, across(where(is.numeric), ~ signif(.x, 3))))
print(f(bind_rows(S))); print(f(bind_rows(Tt)))
