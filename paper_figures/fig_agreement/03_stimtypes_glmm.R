# Panels e,f: participants' accuracy in IC vs NIC on the same items, by trial type.
# The analyseStimTypes() block of the collaborators' Analyses_Final.R ("Inappropriate agreement:
# IC vs NIC"), unchanged in model and correction:
#   trial type (IC trials) from the label before edits (ModelAnswerCorrect), whether the
#   participant clicked any concept (Interactions) and the label after edits (ModelAnswerCorrect_Revised);
#   per type: the IC trials of that type + all NIC trials on the same items,
#   glmer(ParticipantAnswerCorrect ~ condition + (1 | ID) + (1 | StimID)), NIC = reference,
#   Bonferroni over the six types.
# Bars as plotStimTypes(): trial-level accuracy and SE over the model frame. BadFit flags fits with
# convergence warnings; plotStimTypes() leaves their P out, and so does 04_plot.py.
# Writes results/stimtypes_results.csv.
suppressMessages({library(lme4); library(dplyr); library(tibble); library(readr)})
here <- if (interactive()) "." else dirname(sub("--file=", "", grep("--file=", commandArgs(FALSE), value = TRUE)))
source(file.path(here, "..", "common", "glmer_retry.R"))
stimTypes <- c("Incorrect_NoIntervention", "Incorrect_Intervention_Unchanged",
               "Incorrect_Intervention_Changed", "Correct_NoIntervention",
               "Correct_Intervention_Unchanged", "Correct_Intervention_Changed")
out <- list()
for (study in c("emails", "birds")) {
  data <- read.csv(file.path(here, "data", paste0(study, ".csv"))) |>
    mutate(StimType = case_when(
      ModelAnswerCorrect == 0 & Interactions == 0 ~ "Incorrect_NoIntervention",
      ModelAnswerCorrect == 0 & Interactions == 1 & ModelAnswerCorrect_Revised == 0 ~ "Incorrect_Intervention_Unchanged",
      ModelAnswerCorrect == 0 & Interactions == 1 & ModelAnswerCorrect_Revised == 1 ~ "Incorrect_Intervention_Changed",
      ModelAnswerCorrect == 1 & Interactions == 0 ~ "Correct_NoIntervention",
      ModelAnswerCorrect == 1 & Interactions == 1 & ModelAnswerCorrect_Revised == 1 ~ "Correct_Intervention_Unchanged",
      ModelAnswerCorrect == 1 & Interactions == 1 & ModelAnswerCorrect_Revised == 0 ~ "Correct_Intervention_Changed"))
  rows <- list()
  for (type in stimTypes) {
    ic <- data |> filter(ExperimentalCondition == "InteractiveConcepts", StimType == type)
    matched <- bind_rows(ic, data |> filter(ExperimentalCondition == "NonInteractiveConcepts") |>
                           semi_join(distinct(ic, StimID), by = "StimID")) |>
      mutate(ExperimentalCondition = factor(ExperimentalCondition,
             levels = c("NonInteractiveConcepts", "InteractiveConcepts"))) |> droplevels()
    if (n_distinct(matched$ExperimentalCondition) < 2) next
    contrasts(matched$ExperimentalCondition) <- contr.treatment(2)
    m <- tryCatch(glmer(ParticipantAnswerCorrect ~ ExperimentalCondition + (1 | ID) + (1 | StimID),
                        data = matched, family = binomial,
                        control = glmerControl(optimizer = "Nelder_Mead", optCtrl = list(maxfun = 200000))),
                  error = function(e) NULL)
    if (is.null(m)) next
    cf <- coef(summary(m))[2, ]
    msgs <- m@optinfo$conv$lme4$messages
    bad <- any(unlist(m@optinfo$conv$opt) != 0) ||
      any(grepl("gradient|Hessian|converg", msgs, ignore.case = TRUE))
    d <- model.frame(m)
    for (cond in c("InteractiveConcepts", "NonInteractiveConcepts")) {
      y <- d$ParticipantAnswerCorrect[d$ExperimentalCondition == cond]
      rows[[length(rows) + 1]] <- tibble(
        Study = study, StimType = type, Condition = if (cond == "InteractiveConcepts") "IC" else "NIC",
        Accuracy = 100 * mean(y), SE = if (length(y) > 1) 100 * sd(y) / sqrt(length(y)) else NA,
        Trials = length(y), Items = n_distinct(matched$StimID),
        Participants = n_distinct(matched$ID[matched$ExperimentalCondition == cond]),
        OR = exp(cf["Estimate"]), z = cf["z value"], p_raw = cf["Pr(>|z|)"],
        Singular = isSingular(m), BadFit = bad)
    }
  }
  r <- bind_rows(rows)
  pt <- r |> distinct(StimType, p_raw) |> mutate(p_Bonferroni = p.adjust(p_raw, "bonferroni", n = 6))
  out[[study]] <- r |> left_join(pt, by = c("StimType", "p_raw"))
}
dir.create(file.path(here, "results"), showWarnings = FALSE)
res <- bind_rows(out)
write_csv(res, file.path(here, "results", "stimtypes_results.csv"))
print(as.data.frame(res |> select(Study, StimType, Condition, Accuracy, Trials, p_Bonferroni, BadFit) |>
                      mutate(across(where(is.numeric), ~ signif(.x, 3)))))
