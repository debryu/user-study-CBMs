# ******** PREPARE R SESSION ******** ----

# WARNING: 
# The following line of code will remove all objects from the workspace. 
# Please consider saving your workspace.
rm(list=ls())

# WARNING: 
# All currently loaded packages will be detached and unloaded.
# Packages needed to run this script will be loaded. 
# Missing packages will be downloaded and installed.
# Also, the working directory will be automatically 
# set to the location of this script.
# If you did not alter the structure of the folder containing this script 
# and the data, in most cases you should be able to run this script without any 
# manual adjustments in a current version of RStudio.

# Detach and unload packages
if(!is.null(sessionInfo()$otherPkgs)){
  invisible(lapply(paste('package:', names(sessionInfo()$otherPkgs), sep = ""), 
                   detach, character.only = T, unload = T))
}

# Download and install missing packages
requiredPackages <- c(
  
  # Import, transform and write dataset
  "rio",
  
  # Handle data
  "tidyverse",
  
  # Chi-square
  "gmodels",
  
  # GLMM
  "lme4",
  "lmerTest",
  "car",
  "emmeans",
  "ordinal",
  
  # t-test
  "effectsize",
  
  # Check GLMM assumption
  "DHARMa",
  
  # Plots
  "ggplot2",
  "patchwork",
  "grDevices"
  
)

missingPackages <- requiredPackages[!requiredPackages 
                                    %in% installed.packages()[ ,"Package"]]

if(length(missingPackages) > 0){
  install.packages(missingPackages)
}

# Load required packages
invisible(lapply(requiredPackages, require, character.only = T))

# Set working directory to source file location
setwd(dirname(rstudioapi::getActiveDocumentContext()$path)) 

# Set seed to ensure replicability of the results
set.seed(1234)


# ******** IMPORT DATASET ******** ----

remove(list = ls())

# See also datasets for legend explaining meanings of the variables values

# Emails experiment ----
dataEmail_Wide <- import("dataEmail_Wide.csv")
dataEmail_Long <- import("dataEmail_Long.csv")
dataEmail_Interventions <- import("dataEmail_Interventions.csv")
demographicsEmail <- import("demographicsEmail.csv")


# Images experiment ----
# To exclude non-randomly assigned participants, filter(ID < 419)
dataImage_Wide <- import("dataImage_Wide.csv") #|> filter(ID < 419)
dataImage_Long <- import("dataImage_Long.csv") #|> filter(ID < 419)
dataImage_Interventions <- import("dataImage_Interventions.csv")
demographicsImage <- import("demographicsImage.csv")

# Dataset in which all participants who faild the attention check are retained
# dataImage_Wide <- import("dataImage_Wide_NoAttention.csv") 
# dataImage_Long <- import("dataImage_Long_NoAttention.csv")
# dataImage_Interventions <- import("dataImage_Interventions_NoAttention.csv")


# Reconstructing post-intervention prediction of the model ----

finalConcepts <- function(data) {
  
  data <- data |>
    filter(ExperimentalCondition == "InteractiveConcepts", !is.na(StimID))
  
  for (i in 1:6) {
    
    original <- data[[paste0("Feature", i, "_Detected")]]
    clicks <- data[[paste0("Feature", i, "_Clicks")]]
    
    # Even clicks (including zero): restore the original continuous value.
    # Odd clicks: positive originals become -1, other originals become +1.
    data[[paste0("FinalFeature", i)]] <- if_else(
      clicks %% 2 == 0,
      original,
      if_else(original > 0, -1, 1)
    )
  }
  
  data
}


# 2. Reconstruct the final model prediction

icEmail <- finalConcepts(dataEmail_Long) |>
  mutate(
    FinalScore = 
    -1.469 * FinalFeature1 
    -1.318 * FinalFeature2 
    -1.652 * FinalFeature3 
    +0.429 * FinalFeature4 
    +0.605 * FinalFeature5 
    +0.400 * FinalFeature6,
    
    # Email coding: 1 = fraudulent, 0 = legitimate.
    ModelAnswer_Revised = as.integer(FinalScore <= 0),
    ModelAnswerCorrect_Revised = as.integer(
      ModelAnswer_Revised == CorrectAnswer
    )
  )

icImage <- finalConcepts(dataImage_Long) |>
  mutate(
    FinalScore = 
    -0.70998989 * FinalFeature1
    -0.70998989 * FinalFeature2
    -0.70998989 * FinalFeature3
    +0.70998989 * FinalFeature4
    +0.70998989 * FinalFeature5
    +0.70998989 * FinalFeature6,
    
    # Image coding: 1 = Savannah, 0 = Le Conte.
    ModelAnswer_Revised = as.integer(FinalScore > 0),
    ModelAnswerCorrect_Revised = as.integer(
      ModelAnswer_Revised == CorrectAnswer
    )
  )




# ******** SAMPLE CHARACTERISTICS ******** ----

# Emails experiment ----

# Demographics
demographicsEmail_Cleaned <- demographicsEmail |>
  extract(`Completion code`,
          into = c("Score", "Tab", "Checks", "Condition"),
          regex = "(\\d{2})T(\\d{2})A(\\d{1})([A-Za-z])",
          convert = TRUE) |> 
  filter(Checks == 0 & Tab <= 3)

demographicsEmail_Cleaned |>
  group_by(Sex) |> 
  summarise(
    n = n(),
    pct = n/nrow(demographicsEmail_Cleaned))

demographicsEmail_Cleaned |> 
  mutate(Age = as.numeric(Age)) |> 
  summarise(
    meanAge = mean(Age),
    sdAge = sd(Age))


# Previous experience with AI
dataEmail_Wide |> group_by(ExperimentalCondition) |> summarise(n = n())

tableExperience = table(dataEmail_Wide$ExperimentalCondition, dataEmail_Wide$PastExperience)
CrossTable(dataEmail_Wide$ExperimentalCondition, dataEmail_Wide$PastExperience, fisher = TRUE, chisq = TRUE,
           expected = FALSE, sresid = F, prop.r = T, prop.c = F, prop.t = F, prop.chisq = F, format = "SPSS")


# Images experiment ----

# Demographics
demographicsImage_Cleaned <- demographicsImage |>
  extract(`Completion code`,
          into = c("Score", "Tab", "Checks", "Condition"),
          regex = "(\\d{2})T(\\d{2})A(\\d{1})([A-Za-z])",
          convert = TRUE) |> 
  filter(Checks == 0 & Tab <= 3)

demographicsImage_Cleaned |>
  group_by(Sex) |> 
  summarise(
    n = n(),
    pct = n/nrow(demographicsImage_Cleaned))

demographicsImage_Cleaned |> 
  mutate(Age = as.numeric(Age)) |> 
  summarise(
    meanAge = mean(Age),
    sdAge = sd(Age))


# Previous experience with AI
dataImage_Wide |> group_by(ExperimentalCondition) |> summarise(n = n())

tableExperience = table(dataImage_Wide$ExperimentalCondition, dataImage_Wide$PastExperience)
CrossTable(dataImage_Wide$ExperimentalCondition, dataImage_Wide$PastExperience, fisher = TRUE, chisq = TRUE,
           expected = FALSE, sresid = F, prop.r = T, prop.c = F, prop.t = F, prop.chisq = F, format = "SPSS")





# ******** MODEL ACCURACY ******** ----

dataEmail_Long_IC <- dataEmail_Long |> filter(ExperimentalCondition == "InteractiveConcepts") 
dataImage_Long_IC <- dataImage_Long |> filter(ExperimentalCondition == "InteractiveConcepts") 


# Cases in which interventions changed the prediction ----

# Emails experiment
icEmail |> 
  summarise(
    N_Trials = n(),
    N_Changed = sum(ModelAnswer_Revised != ModelAnswer),
    N_Unchanged = N_Trials - N_Changed,
    ProportionChanged = N_Changed / N_Trials,
  )

# Images experiment
icImage |> 
  summarise(
    N_Trials = n(),
    N_Changed = sum(ModelAnswer_Revised != ModelAnswer),
    N_Unchanged = N_Trials - N_Changed,
    ProportionChanged = N_Changed / N_Trials,
  )
  



# When are interventions performed? ----

# Emails experiment

# Proportion of participants who never intervened on concepts
dataEmail_Wide |>
  filter(ExperimentalCondition == "InteractiveConcepts") |>
  mutate(
    Interaction = if_else(
      TotalInteractions == 0,
      "Never interacted",
      "Interacted at least once"
    )
  ) |>
  count(Interaction) |>
  mutate(Percentage = 100 * n / sum(n))

# Average number of trials in which participants performed at least one intervention
dataEmail_Long_IC |> 
  group_by(ID) |> 
  summarise(NTrialsInteracted = sum(Interactions == 1)) |> 
  summarise(
    M = mean(NTrialsInteracted),
    SD = sd(NTrialsInteracted)
  )

# Type of interventions performed
dataEmail_Interventions |> 
  group_by(ModelConceptDetectionCorrect, Clicks_Binary) |> 
  summarise(n = n()) |> 
  mutate(percentage = n/sum(n))

dataEmail_Interventions$ModelConceptDetectionCorrect = as.factor(dataEmail_Interventions$ModelConceptDetectionCorrect)
contrasts(dataEmail_Interventions$ModelConceptDetectionCorrect) = contr.sum(2)/2

glmm <- glmer(Clicks_Binary ~ ModelConceptDetectionCorrect + (1 | ID) + (1 | StimID) + (1 | Concept),
              data = dataEmail_Interventions,              
              family = binomial(link="logit"),
              control = glmerControl(optimizer = "bobyqa"),
              nAGQ = 1)

summary(glmm)
exp(fixef(glmm))
exp(confint.merMod(glmm, method = "Wald"))


# Images experiment

# Proportion of participants who never intervened on concepts
dataImage_Wide |>
  filter(ExperimentalCondition == "InteractiveConcepts") |>
  mutate(
    Interaction = if_else(
      TotalInteractions == 0,
      "Never interacted",
      "Interacted at least once"
    )
  ) |>
  count(Interaction) |>
  mutate(Percentage = 100 * n / sum(n))

# Average number of trials in which participants performed at least one intervention
dataImage_Long_IC |> 
  group_by(ID) |> 
  summarise(NTrialsInteracted = sum(Interactions == 1)) |> 
  summarise(
    M = mean(NTrialsInteracted),
    SD = sd(NTrialsInteracted)
  )

# Type of interventions performed
dataImage_Interventions |> 
  group_by(ModelConceptDetectionCorrect, Clicks_Binary) |> 
  summarise(n = n()) |> 
  mutate(percentage = n/sum(n))

dataImage_Interventions$ModelConceptDetectionCorrect = as.factor(dataImage_Interventions$ModelConceptDetectionCorrect)
contrasts(dataImage_Interventions$ModelConceptDetectionCorrect) = contr.sum(2)/2

glmm <- glmer(
  Clicks_Binary ~ ModelConceptDetectionCorrect + (1 | ID) + (1 | StimID) + (1 | Concept),
  data = dataImage_Interventions,
  family = binomial(link="logit"),
  control = glmerControl(optimizer = "bobyqa"),
  nAGQ = 1
)
  
summary(glmm)
exp(fixef(glmm))
exp(confint.merMod(glmm, method = "Wald"))



# Impact of interventions on model accuracy ----

# Emails experiment
prepostModelAccuracy_Email <- icEmail |>
  group_by(ID) |>
  summarise(
    Pre = mean(ModelAnswerCorrect == 1),
    Post = mean(ModelAnswerCorrect_Revised == 1),
  )

t.test(prepostModelAccuracy_Email$Pre, prepostModelAccuracy_Email$Post, paired = TRUE)
cohens_d(prepostModelAccuracy_Email$Pre, prepostModelAccuracy_Email$Post, paired = TRUE)


# Images experiment
prepostModelAccuracy_Image <- icImage |>
  group_by(ID) |>
  summarise(
    Pre = mean(ModelAnswerCorrect == 1),
    Post = mean(ModelAnswerCorrect_Revised == 1),
  )

t.test(prepostModelAccuracy_Image$Pre, prepostModelAccuracy_Image$Post, paired = TRUE)
cohens_d(prepostModelAccuracy_Image$Pre, prepostModelAccuracy_Image$Post, paired = TRUE)


# ******** HUMAN ACCURACY ******** ----

# Comparison with accuracy of the model ----

# Emails experiment
ParticipantsvsModel_Email <- dataEmail_Long |>
  group_by(ID, ExperimentalCondition) |>
  summarise(
    Model = mean(ModelAnswerCorrect == 1),
    Participant = mean(ParticipantAnswerCorrect == 1),
  )

ParticipantsvsModel_Email |> 
  group_by(ExperimentalCondition) |> 
  summarise(
    M = mean(Participant),
    SD = sd(Participant),
    MMod = mean(Model),
    SDMod = sd(Model)
  )

NSEmail <- ParticipantsvsModel_Email |> filter(ExperimentalCondition == "NoSupport") |> droplevels() |> 
  with(t.test(Model, Participant, paired = TRUE))
NSDEmail<- ParticipantsvsModel_Email |> filter(ExperimentalCondition == "NoSupport") |> droplevels() |> 
  with(effectsize::cohens_d(Model, Participant, paired = TRUE))

LOEmail <- ParticipantsvsModel_Email |> filter(ExperimentalCondition == "LabelOnly") |> droplevels() |> 
  with(t.test(Model, Participant, paired = TRUE))
LODEmail<- ParticipantsvsModel_Email |> filter(ExperimentalCondition == "LabelOnly") |> droplevels() |> 
  with(effectsize::cohens_d(Model, Participant, paired = TRUE))

NICEmail <- ParticipantsvsModel_Email |> filter(ExperimentalCondition == "NonInteractiveConcepts") |> droplevels() |> 
  with(t.test(Model, Participant, paired = TRUE))
NICDEmail<- ParticipantsvsModel_Email |> filter(ExperimentalCondition == "NonInteractiveConcepts") |> droplevels() |> 
  with(effectsize::cohens_d(Model, Participant, paired = TRUE))

ICEmail <- ParticipantsvsModel_Email |> filter(ExperimentalCondition == "InteractiveConcepts") |> droplevels() |> 
  with(t.test(Model, Participant, paired = TRUE))
ICDEmail<- ParticipantsvsModel_Email |> filter(ExperimentalCondition == "InteractiveConcepts") |> droplevels() |> 
  with(effectsize::cohens_d(Model, Participant, paired = TRUE))

p.adjust(c(NSEmail$p.value,
           LOEmail$p.value,
           NICEmail$p.value,
           ICEmail$p.value), method = "bonferroni")


# Images experiment
ParticipantsvsModel_Image <- dataImage_Long |>
  group_by(ID, ExperimentalCondition) |>
  summarise(
    Model = mean(ModelAnswerCorrect == 1),
    Participant = mean(ParticipantAnswerCorrect == 1),
  )

ParticipantsvsModel_Image |> 
  group_by(ExperimentalCondition) |> 
  summarise(
    MPart = mean(Participant),
    SDPart = sd(Participant),
    MMod = mean(Model),
    SDMod = sd(Model)
  )

NSImage <- ParticipantsvsModel_Image |> filter(ExperimentalCondition == "NoSupport") |> droplevels() |> 
  with(t.test(Model, Participant, paired = TRUE))
NSDImage<- ParticipantsvsModel_Image |> filter(ExperimentalCondition == "NoSupport") |> droplevels() |> 
  with(effectsize::cohens_d(Model, Participant, paired = TRUE))

LOImage <- ParticipantsvsModel_Image |> filter(ExperimentalCondition == "LabelOnly") |> droplevels() |> 
  with(t.test(Model, Participant, paired = TRUE))
LODImage<- ParticipantsvsModel_Image |> filter(ExperimentalCondition == "LabelOnly") |> droplevels() |> 
  with(effectsize::cohens_d(Model, Participant, paired = TRUE))

NICImage <- ParticipantsvsModel_Image |> filter(ExperimentalCondition == "NonInteractiveConcepts") |> droplevels() |> 
  with(t.test(Model, Participant, paired = TRUE))
NICDImage<- ParticipantsvsModel_Image |> filter(ExperimentalCondition == "NonInteractiveConcepts") |> droplevels() |> 
  with(effectsize::cohens_d(Model, Participant, paired = TRUE))

ICImage <- ParticipantsvsModel_Image |> filter(ExperimentalCondition == "InteractiveConcepts") |> droplevels() |> 
  with(t.test(Model, Participant, paired = TRUE))
ICDImage<- ParticipantsvsModel_Image |> filter(ExperimentalCondition == "InteractiveConcepts") |> droplevels() |> 
  with(effectsize::cohens_d(Model, Participant, paired = TRUE))

p.adjust(c(NSImage$p.value,
           LOImage$p.value,
           NICImage$p.value,
           ICImage$p.value), method = "bonferroni")


# Comparison between conditions ----

# Emails experiment
dataEmail_Long$ExperimentalCondition = as.factor(dataEmail_Long$ExperimentalCondition)
contrasts(dataEmail_Long$ExperimentalCondition) = contr.sum(4)/2

glmmEmail <- glmer(ParticipantAnswerCorrect ~ ExperimentalCondition + (1 | ID) + (1 | StimID),
              data = dataEmail_Long,
              family = binomial(link="logit"),
              control = glmerControl(optimizer = "bobyqa"),
              nAGQ = 1)

summary(glmmEmail)
Anova(glmmEmail, type = "III")
exp(fixef(glmmEmail))
exp(confint.merMod(glmmEmail, method = "Wald"))

# Comparison of the four conditions with one another
comparisonsEmail <- emmeans(glmmEmail, pairwise~ExperimentalCondition, type = "response", adjust = "bonferroni")

summary(
  comparisonsEmail$contrasts,
  infer = c(TRUE, TRUE),  # confidence intervals and tests
  type = "response",
  level = 0.95,
  adjust = "bonferroni"
)


# Images experiment
dataImage_Long$ExperimentalCondition = as.factor(dataImage_Long$ExperimentalCondition)
contrasts(dataImage_Long$ExperimentalCondition) = contr.sum(4)/2

glmmImage <- glmer(ParticipantAnswerCorrect ~ ExperimentalCondition + (1 | ID) + (1 | StimID),
              data = dataImage_Long,
              family = binomial(link="logit"),
              control = glmerControl(optimizer = "bobyqa"),
              nAGQ = 1)

summary(glmmImage)
Anova(glmmImage, type = "III")
exp(fixef(glmmImage))
exp(confint.merMod(glmmImage, method = "Wald"))

comparisonsImage <- emmeans(glmmImage, pairwise~ExperimentalCondition, type = "response", adjust = "bonferroni")

summary(
  comparisonsImage$contrasts,
  infer = c(TRUE, TRUE),  # confidence intervals and tests
  type = "response",
  level = 0.95,
  adjust = "bonferroni"
)


# ******** OPTIMAL CONFIGURATION ACCURACY ******** ----

# Prepare data ----

data5_Email <- bind_rows(
  
  dataEmail_Long |>
    transmute(
      ID = as.character(ID),
      StimID = as.character(StimID),
      ExperimentalCondition = as.character(ExperimentalCondition),
      Accuracy = ParticipantAnswerCorrect,
      ModelAccuracy = ModelAnswerCorrect
    ),
  
  icEmail |>
    transmute(
      ID = as.character(ID),
      StimID = as.character(StimID),
      ExperimentalCondition = "Team",
      Accuracy = ModelAnswerCorrect_Revised,
      ModelAccuracy = ModelAnswerCorrect
    )
  
) |>
  mutate(
    ID = factor(ID),
    StimID = factor(StimID),
    
    ExperimentalCondition = factor(
      ExperimentalCondition,
      levels = c(
        "NoSupport",
        "LabelOnly",
        "NonInteractiveConcepts",
        "InteractiveConcepts",
        "Team"
      )
    ),
    
    # Assumes each item appears once per participant
    # IC human and team outcomes share this identifier
    TrialID = interaction(ID, StimID, drop = TRUE)
  )


data5_Image <- bind_rows(
  
  dataImage_Long |>
    transmute(
      ID = as.character(ID),
      StimID = as.character(StimID),
      ExperimentalCondition = as.character(ExperimentalCondition),
      Accuracy = ParticipantAnswerCorrect,
      ModelAccuracy = ModelAnswerCorrect
    ),
  
  icImage |>
    transmute(
      ID = as.character(ID),
      StimID = as.character(StimID),
      ExperimentalCondition = "Team",
      Accuracy = ModelAnswerCorrect_Revised,
      ModelAccuracy = ModelAnswerCorrect
    )
  
) |>
  mutate(
    ID = factor(ID),
    StimID = factor(StimID),
    
    ExperimentalCondition = factor(
      ExperimentalCondition,
      levels = c(
        "NoSupport",
        "LabelOnly",
        "NonInteractiveConcepts",
        "InteractiveConcepts",
        "Team"
      )
    ),
    
    # Assumes each item appears once per participant
    # IC human and team outcomes share this identifier
    TrialID = interaction(ID, StimID, drop = TRUE)
  )


# Comparison with accuracy of the model ----

# Emails experiment
ParticipantsvsModel_Email <- data5_Email |>
  group_by(ID, ExperimentalCondition) |>
  summarise(
    Model = mean(ModelAccuracy == 1),
    Participant = mean(Accuracy == 1),
  )

ParticipantsvsModel_Email |> 
  group_by(ExperimentalCondition) |> 
  summarise(
    M = mean(Participant),
    SD = sd(Participant),
    MMod = mean(Model),
    SDMod = sd(Model)
  )

NSEmail <- ParticipantsvsModel_Email |> filter(ExperimentalCondition == "NoSupport") |> droplevels() |> 
  with(t.test(Model, Participant, paired = TRUE))
NSDEmail<- ParticipantsvsModel_Email |> filter(ExperimentalCondition == "NoSupport") |> droplevels() |> 
  with(effectsize::cohens_d(Model, Participant, paired = TRUE))

LOEmail <- ParticipantsvsModel_Email |> filter(ExperimentalCondition == "LabelOnly") |> droplevels() |> 
  with(t.test(Model, Participant, paired = TRUE))
LODEmail<- ParticipantsvsModel_Email |> filter(ExperimentalCondition == "LabelOnly") |> droplevels() |> 
  with(effectsize::cohens_d(Model, Participant, paired = TRUE))

NICEmail <- ParticipantsvsModel_Email |> filter(ExperimentalCondition == "NonInteractiveConcepts") |> droplevels() |> 
  with(t.test(Model, Participant, paired = TRUE))
NICDEmail<- ParticipantsvsModel_Email |> filter(ExperimentalCondition == "NonInteractiveConcepts") |> droplevels() |> 
  with(effectsize::cohens_d(Model, Participant, paired = TRUE))

ICEmail <- ParticipantsvsModel_Email |> filter(ExperimentalCondition == "InteractiveConcepts") |> droplevels() |> 
  with(t.test(Model, Participant, paired = TRUE))
ICDEmail<- ParticipantsvsModel_Email |> filter(ExperimentalCondition == "InteractiveConcepts") |> droplevels() |> 
  with(effectsize::cohens_d(Model, Participant, paired = TRUE))

TeamEmail <- ParticipantsvsModel_Email |> filter(ExperimentalCondition == "Team") |> droplevels() |> 
  with(t.test(Model, Participant, paired = TRUE))
TeamDEmail<- ParticipantsvsModel_Email |> filter(ExperimentalCondition == "Team") |> droplevels() |> 
  with(effectsize::cohens_d(Model, Participant, paired = TRUE))

p.adjust(c(NSEmail$p.value,
           LOEmail$p.value,
           NICEmail$p.value,
           ICEmail$p.value,
           TeamEmail$p.value), method = "bonferroni")


# Images experiment
ParticipantsvsModel_Image <- data5_Image |>
  group_by(ID, ExperimentalCondition) |>
  summarise(
    Model = mean(ModelAccuracy == 1),
    Participant = mean(Accuracy == 1),
  )

ParticipantsvsModel_Image |> 
  group_by(ExperimentalCondition) |> 
  summarise(
    MPart = mean(Participant),
    SDPart = sd(Participant),
    MMod = mean(Model),
    SDMod = sd(Model)
  )

NSImage <- ParticipantsvsModel_Image |> filter(ExperimentalCondition == "NoSupport") |> droplevels() |> 
  with(t.test(Model, Participant, paired = TRUE))
NSDImage<- ParticipantsvsModel_Image |> filter(ExperimentalCondition == "NoSupport") |> droplevels() |> 
  with(effectsize::cohens_d(Model, Participant, paired = TRUE))

LOImage <- ParticipantsvsModel_Image |> filter(ExperimentalCondition == "LabelOnly") |> droplevels() |> 
  with(t.test(Model, Participant, paired = TRUE))
LODImage<- ParticipantsvsModel_Image |> filter(ExperimentalCondition == "LabelOnly") |> droplevels() |> 
  with(effectsize::cohens_d(Model, Participant, paired = TRUE))

NICImage <- ParticipantsvsModel_Image |> filter(ExperimentalCondition == "NonInteractiveConcepts") |> droplevels() |> 
  with(t.test(Model, Participant, paired = TRUE))
NICDImage<- ParticipantsvsModel_Image |> filter(ExperimentalCondition == "NonInteractiveConcepts") |> droplevels() |> 
  with(effectsize::cohens_d(Model, Participant, paired = TRUE))

ICImage <- ParticipantsvsModel_Image |> filter(ExperimentalCondition == "InteractiveConcepts") |> droplevels() |> 
  with(t.test(Model, Participant, paired = TRUE))
ICDImage<- ParticipantsvsModel_Image |> filter(ExperimentalCondition == "InteractiveConcepts") |> droplevels() |> 
  with(effectsize::cohens_d(Model, Participant, paired = TRUE))

TeamImage <- ParticipantsvsModel_Image |> filter(ExperimentalCondition == "Team") |> droplevels() |> 
  with(t.test(Model, Participant, paired = TRUE))
TeamDImage<- ParticipantsvsModel_Image |> filter(ExperimentalCondition == "Team") |> droplevels() |> 
  with(effectsize::cohens_d(Model, Participant, paired = TRUE))

p.adjust(c(NSImage$p.value,
           LOImage$p.value,
           NICImage$p.value,
           ICImage$p.value,
           TeamImage$p.value), method = "bonferroni")



# Comparison between conditions ----

# Emails experiment
data5_Email$ExperimentalCondition = as.factor(data5_Email$ExperimentalCondition)
contrasts(data5_Email$ExperimentalCondition) = contr.sum(5)/2

glmmEmail <- glmer(Accuracy ~ ExperimentalCondition + (1 | ID) + (1 | StimID) + (1 | TrialID),
                   data = data5_Email,
                   family = binomial(link="logit"),
                   control = glmerControl(optimizer = "bobyqa"),
                   nAGQ = 1)

summary(glmmEmail)
Anova(glmmEmail, type = "III")
exp(fixef(glmmEmail))
exp(confint.merMod(glmmEmail, method = "Wald"))

# Comparison of the four conditions with one another
comparisonsEmail <- emmeans(glmmEmail, pairwise~ExperimentalCondition, type = "response", adjust = "bonferroni")

summary(
  comparisonsEmail$contrasts,
  infer = c(TRUE, TRUE),  # confidence intervals and tests
  type = "response",
  level = 0.95,
  adjust = "bonferroni"
)


# Images experiment
data5_Image$ExperimentalCondition = as.factor(data5_Image$ExperimentalCondition)
contrasts(data5_Image$ExperimentalCondition) = contr.sum(5)/2

glmmImage <- glmer(Accuracy ~ ExperimentalCondition + (1 | ID) + (1 | StimID) + (1 | TrialID),
                   data = data5_Image,
                   family = binomial(link="logit"),
                   control = glmerControl(optimizer = "bobyqa"),
                   nAGQ = 1)

summary(glmmImage)
Anova(glmmImage, type = "III")
exp(fixef(glmmImage))
exp(confint.merMod(glmmImage, method = "Wald"))

comparisonsImage <- emmeans(glmmImage, pairwise~ExperimentalCondition, type = "response", adjust = "bonferroni")

summary(
  comparisonsImage$contrasts,
  infer = c(TRUE, TRUE),  # confidence intervals and tests
  type = "response",
  level = 0.95,
  adjust = "bonferroni"
)




# ******** AGREEMENT ******** ----

# Overall agreement ----

# Emails experiment
dataEmail_Long <- dataEmail_Long |> 
  mutate(ModelAnswer_Revised = ModelAnswer,
         ModelAnswerCorrect_Revised = ModelAnswerCorrect) |> 
  rows_update(
    icEmail |> select(ID, StimID, ModelAnswer_Revised, ModelAnswerCorrect_Revised),
    by = c("ID", "StimID")
  ) |> 
  mutate(Agreement_Binary = ParticipantAnswer == ModelAnswer_Revised)

dataEmail_Long |> 
  filter(ExperimentalCondition != "NoSupport") |> droplevels() |> 
  group_by(ID, ExperimentalCondition) |> 
  summarise(Agreement = mean(Agreement_Binary)) |> 
  group_by(ExperimentalCondition) |> 
  summarise(M = mean(Agreement),
            SD = sd(Agreement))

dataEmail_Long_OnlyAISupport = dataEmail_Long |> filter(ExperimentalCondition != "NoSupport") |> droplevels()

dataEmail_Long_OnlyAISupport$ExperimentalCondition = as.factor(dataEmail_Long_OnlyAISupport$ExperimentalCondition)
contrasts(dataEmail_Long_OnlyAISupport$ExperimentalCondition) = contr.sum(3)/2

glmmEmail <- glmer(Agreement_Binary ~ ExperimentalCondition + (1 | ID) + (1 | StimID),
                   data = dataEmail_Long_OnlyAISupport,
                   family = binomial(link="logit"),
                   control = glmerControl(optimizer = "bobyqa"),
                   nAGQ = 1)

summary(glmmEmail)
Anova(glmmEmail, type = "III")
exp(fixef(glmmEmail))
exp(confint.merMod(glmmEmail, method = "Wald"))

# Comparison of the four conditions with one another
comparisonsEmail <- emmeans(glmmEmail, pairwise~ExperimentalCondition, type = "response", adjust = "bonferroni")

summary(
  comparisonsEmail$contrasts,
  infer = c(TRUE, TRUE),  # confidence intervals and tests
  type = "response",
  level = 0.95,
  adjust = "bonferroni"
)


# Images experiment
dataImage_Long <- dataImage_Long |> 
  mutate(ModelAnswer_Revised = ModelAnswer,
         ModelAnswerCorrect_Revised = ModelAnswerCorrect) |> 
  rows_update(
    icImage |> select(ID, StimID, ModelAnswer_Revised, ModelAnswerCorrect_Revised),
    by = c("ID", "StimID")
  ) |> 
  mutate(Agreement_Binary = ParticipantAnswer == ModelAnswer_Revised)

dataImage_Long |> 
  filter(ExperimentalCondition != "NoSupport") |> droplevels() |> 
  group_by(ID, ExperimentalCondition) |> 
  summarise(Agreement = mean(Agreement_Binary)) |> 
  group_by(ExperimentalCondition) |> 
  summarise(M = mean(Agreement),
            SD = sd(Agreement))

dataImage_Long_OnlyAISupport = dataImage_Long |> filter(ExperimentalCondition != "NoSupport") |> droplevels()

dataImage_Long_OnlyAISupport$ExperimentalCondition = as.factor(dataImage_Long_OnlyAISupport$ExperimentalCondition)
contrasts(dataImage_Long_OnlyAISupport$ExperimentalCondition) = contr.sum(3)/2

glmmImage <- glmer(Agreement_Binary ~ ExperimentalCondition + (1 | ID) + (1 | StimID),
                   data = dataImage_Long_OnlyAISupport,
                   family = binomial(link="logit"),
                   control = glmerControl(optimizer = "bobyqa"),
                   nAGQ = 1)

summary(glmmImage)
Anova(glmmImage, type = "III")
exp(fixef(glmmImage))
exp(confint.merMod(glmmImage, method = "Wald"))

# Comparison of the four conditions with one another
comparisonsImage <- emmeans(glmmImage, pairwise~ExperimentalCondition, type = "response", adjust = "bonferroni")

summary(
  comparisonsImage$contrasts,
  infer = c(TRUE, TRUE),  # confidence intervals and tests
  type = "response",
  level = 0.95,
  adjust = "bonferroni"
)


# Appropriate agreement ----

# Emails experiment
dataEmail_Long |> 
  filter(ExperimentalCondition != "NoSupport" & ModelAnswerCorrect_Revised == 1) |> droplevels() |>
  group_by(ID, ExperimentalCondition) |> 
  summarise(Agreement = mean(Agreement_Binary)) |> 
  group_by(ExperimentalCondition) |> 
  summarise(M = mean(Agreement),
            SD = sd(Agreement))

dataEmail_Long_OnlyAISupport_Appropriate = dataEmail_Long |> 
  filter(ExperimentalCondition != "NoSupport" & ModelAnswerCorrect_Revised == 1) |> droplevels()

dataEmail_Long_OnlyAISupport_Appropriate$ExperimentalCondition = as.factor(dataEmail_Long_OnlyAISupport_Appropriate$ExperimentalCondition)
contrasts(dataEmail_Long_OnlyAISupport_Appropriate$ExperimentalCondition) = contr.sum(3)/2

glmmEmail <- glmer(Agreement_Binary ~ ExperimentalCondition + (1 | ID) + (1 | StimID),
                   data = dataEmail_Long_OnlyAISupport_Appropriate,
                   family = binomial(link="logit"),
                   control = glmerControl(optimizer = "bobyqa"),
                   nAGQ = 1)

summary(glmmEmail)
Anova(glmmEmail, type = "III")
exp(fixef(glmmEmail))
exp(confint.merMod(glmmEmail, method = "Wald"))

# Comparison of the four conditions with one another
comparisonsEmail <- emmeans(glmmEmail, pairwise~ExperimentalCondition, type = "response", adjust = "bonferroni")

summary(
  comparisonsEmail$contrasts,
  infer = c(TRUE, TRUE),  # confidence intervals and tests
  type = "response",
  level = 0.95,
  adjust = "bonferroni"
)



# Images experiment
dataImage_Long |> 
  filter(ExperimentalCondition != "NoSupport" & ModelAnswerCorrect_Revised == 1) |> droplevels() |>
  group_by(ID, ExperimentalCondition) |> 
  summarise(Agreement = mean(Agreement_Binary)) |> 
  group_by(ExperimentalCondition) |> 
  summarise(M = mean(Agreement),
            SD = sd(Agreement))

dataImage_Long_OnlyAISupport_Appropriate = dataImage_Long |> 
  filter(ExperimentalCondition != "NoSupport" & ModelAnswerCorrect_Revised == 1) |> droplevels()

dataImage_Long_OnlyAISupport_Appropriate$ExperimentalCondition = as.factor(dataImage_Long_OnlyAISupport_Appropriate$ExperimentalCondition)
contrasts(dataImage_Long_OnlyAISupport_Appropriate$ExperimentalCondition) = contr.sum(3)/2

glmmImage <- glmer(Agreement_Binary ~ ExperimentalCondition + (1 | ID) + (1 | StimID),
                   data = dataImage_Long_OnlyAISupport_Appropriate,
                   family = binomial(link="logit"),
                   control = glmerControl(optimizer = "bobyqa"),
                   nAGQ = 1)

summary(glmmImage)
Anova(glmmImage, type = "III")
exp(fixef(glmmImage))
exp(confint.merMod(glmmImage, method = "Wald"))

# Comparison of the four conditions with one another
comparisonsImage <- emmeans(glmmImage, pairwise~ExperimentalCondition, type = "response", adjust = "bonferroni")

summary(
  comparisonsImage$contrasts,
  infer = c(TRUE, TRUE),  # confidence intervals and tests
  type = "response",
  level = 0.95,
  adjust = "bonferroni"
)



# Inappropriate agreement ----

# Emails experiment
dataEmail_Long |> 
  filter(ExperimentalCondition != "NoSupport" & ModelAnswerCorrect_Revised == 0) |> droplevels() |>
  group_by(ID, ExperimentalCondition) |> 
  summarise(Agreement = mean(Agreement_Binary)) |> 
  group_by(ExperimentalCondition) |> 
  summarise(M = mean(Agreement),
            SD = sd(Agreement))

dataEmail_Long_OnlyAISupport_Inappropriate = dataEmail_Long |> 
  filter(ExperimentalCondition != "NoSupport" & ModelAnswerCorrect_Revised == 0) |> droplevels()

dataEmail_Long_OnlyAISupport_Inappropriate$ExperimentalCondition = as.factor(dataEmail_Long_OnlyAISupport_Inappropriate$ExperimentalCondition)
contrasts(dataEmail_Long_OnlyAISupport_Inappropriate$ExperimentalCondition) = contr.sum(3)/2

glmmEmail <- glmer(Agreement_Binary ~ ExperimentalCondition + (1 | ID) + (1 | StimID),
                   data = dataEmail_Long_OnlyAISupport_Inappropriate,
                   family = binomial(link="logit"),
                   control = glmerControl(optimizer = "bobyqa"),
                   nAGQ = 1)

summary(glmmEmail)
Anova(glmmEmail, type = "III")
exp(fixef(glmmEmail))
exp(confint.merMod(glmmEmail, method = "Wald"))

# Comparison of the four conditions with one another
comparisonsEmail <- emmeans(glmmEmail, pairwise~ExperimentalCondition, type = "response", adjust = "bonferroni")

summary(
  comparisonsEmail$contrasts,
  infer = c(TRUE, TRUE),  # confidence intervals and tests
  type = "response",
  level = 0.95,
  adjust = "bonferroni"
)


# Images experiment
dataImage_Long |> 
  filter(ExperimentalCondition != "NoSupport" & ModelAnswerCorrect_Revised == 0) |> droplevels() |>
  group_by(ID, ExperimentalCondition) |> 
  summarise(Agreement = mean(Agreement_Binary)) |> 
  group_by(ExperimentalCondition) |> 
  summarise(M = mean(Agreement),
            SD = sd(Agreement))

dataEmail_Image_OnlyAISupport_Inappropriate = dataImage_Long |> 
  filter(ExperimentalCondition != "NoSupport" & ModelAnswerCorrect_Revised == 0) |> droplevels()

dataEmail_Image_OnlyAISupport_Inappropriate$ExperimentalCondition = as.factor(dataEmail_Image_OnlyAISupport_Inappropriate$ExperimentalCondition)
contrasts(dataEmail_Image_OnlyAISupport_Inappropriate$ExperimentalCondition) = contr.sum(3)/2

glmmImage <- glmer(Agreement_Binary ~ ExperimentalCondition + (1 | ID) + (1 | StimID),
                   data = dataEmail_Image_OnlyAISupport_Inappropriate,
                   family = binomial(link="logit"),
                   control = glmerControl(optimizer = "bobyqa"),
                   nAGQ = 1)

summary(glmmImage)
Anova(glmmImage, type = "III")
exp(fixef(glmmImage))
exp(confint.merMod(glmmImage, method = "Wald"))

# Comparison of the four conditions with one another
comparisonsImage <- emmeans(glmmImage, pairwise~ExperimentalCondition, type = "response", adjust = "bonferroni")

summary(
  comparisonsImage$contrasts,
  infer = c(TRUE, TRUE),  # confidence intervals and tests
  type = "response",
  level = 0.95,
  adjust = "bonferroni"
)


# Inappropriate agreement: IC vs NIC ----

dataEmail_Long <- dataEmail_Long |> 
  mutate(StimType = case_when(
    ModelAnswerCorrect == 0 & Interactions == 0 ~ "Incorrect_NoIntervention", 
    ModelAnswerCorrect == 0 & Interactions == 1 & ModelAnswerCorrect_Revised == 0 ~ "Incorrect_Intervention_Unchanged",
    ModelAnswerCorrect == 0 & Interactions == 1 & ModelAnswerCorrect_Revised == 1 ~ "Incorrect_Intervention_Changed",
    ModelAnswerCorrect == 1 & Interactions == 0 ~ "Correct_NoIntervention",
    ModelAnswerCorrect == 1 & Interactions == 1 & ModelAnswerCorrect_Revised == 1 ~ "Correct_Intervention_Unchanged",
    ModelAnswerCorrect == 1 & Interactions == 1 & ModelAnswerCorrect_Revised == 0 ~ "Correct_Intervention_Changed"
  ))

dataImage_Long <- dataImage_Long |> 
  mutate(StimType = case_when(
    ModelAnswerCorrect == 0 & Interactions == 0 ~ "Incorrect_NoIntervention", 
    ModelAnswerCorrect == 0 & Interactions == 1 & ModelAnswerCorrect_Revised == 0 ~ "Incorrect_Intervention_Unchanged",
    ModelAnswerCorrect == 0 & Interactions == 1 & ModelAnswerCorrect_Revised == 1 ~ "Incorrect_Intervention_Changed",
    ModelAnswerCorrect == 1 & Interactions == 0 ~ "Correct_NoIntervention",
    ModelAnswerCorrect == 1 & Interactions == 1 & ModelAnswerCorrect_Revised == 1 ~ "Correct_Intervention_Unchanged",
    ModelAnswerCorrect == 1 & Interactions == 1 & ModelAnswerCorrect_Revised == 0 ~ "Correct_Intervention_Changed"
  ))


analyseStimTypes <- function(data) {
  
  stimTypes <- c(
    "Incorrect_NoIntervention",
    "Incorrect_Intervention_Unchanged",
    "Incorrect_Intervention_Changed",
    "Correct_NoIntervention",
    "Correct_Intervention_Unchanged",
    "Correct_Intervention_Changed"
  )
  
  models <- list()
  descriptives <- list()
  
  tests <- tibble(
    StimType = stimTypes,
    OR_IC_vs_NIC = NA_real_,
    z = NA_real_,
    p_raw = NA_real_,
    Singular = NA
  )
  
  for (i in seq_along(stimTypes)) {
    
    type <- stimTypes[i]
    
    cat("\n\n==========", type, "==========\n")
    
    # Select the relevant IC trials
    ic <- data |>
      filter(
        ExperimentalCondition == "InteractiveConcepts",
        StimType == type
      )
    
    # Add NIC responses to the same items
    matched <- bind_rows(
      ic,
      data |>
        filter(ExperimentalCondition == "NonInteractiveConcepts") |>
        semi_join(distinct(ic, StimID), by = "StimID")
    ) |>
      mutate(
        ExperimentalCondition = factor(
          ExperimentalCondition,
          levels = c(
            "NonInteractiveConcepts",
            "InteractiveConcepts"
          )
        )
      ) |>
      droplevels()
    
    if (n_distinct(matched$ExperimentalCondition) < 2) {
      cat("Skipped: observations are required in both conditions.\n")
      next
    }
    
    # Descriptives: accuracy across individual trials
    descriptive <- matched |>
      group_by(ExperimentalCondition) |>
      summarise(
        Trials = n(),
        Participants = n_distinct(ID),
        Items = n_distinct(StimID),
        Accuracy = mean(ParticipantAnswerCorrect),
        .groups = "drop"
      )
    
    descriptives[[type]] <- descriptive
    print(descriptive)
    
    # Treatment coding: NIC is the reference condition
    contrasts(matched$ExperimentalCondition) <- contr.treatment(2)
    
    model <- tryCatch(
      glmer(
        ParticipantAnswerCorrect ~ ExperimentalCondition +
          (1 | ID) + (1 | StimID),
        data = matched,
        family = binomial,
        control = glmerControl(
          optimizer = "Nelder_Mead",
          optCtrl = list(maxfun = 200000)
        )
      ),
      error = function(e) {
        cat("Model could not be fitted:", conditionMessage(e), "\n")
        NULL
      }
    )
    
    if (is.null(model)) next
    
    models[[type]] <- model
    
    print(summary(model))
    
    # With two conditions, the second coefficient tests IC versus NIC
    coefficient <- coef(summary(model))[2, ]
    
    tests$OR_IC_vs_NIC[i] <- exp(coefficient["Estimate"])
    tests$z[i] <- coefficient["z value"]
    tests$p_raw[i] <- coefficient["Pr(>|z|)"]
    tests$Singular[i] <- isSingular(model)
  }
  
  # Correct across the six planned comparisons
  tests <- tests |>
    mutate(
      p_Bonferroni = p.adjust(
        p_raw,
        method = "bonferroni",
        n = length(stimTypes)
      )
    )
  
  cat("\n\n========== ALL COMPARISONS ==========\n")
  print(tests, width = Inf)
  
  invisible(list(
    descriptives = descriptives,
    tests = tests,
    models = models
  ))
}

resultsEmail <- analyseStimTypes(dataEmail_Long)
resultsImage <- analyseStimTypes(dataImage_Long)


# ******** PERFECT USERS BENCHMARK ******** ----

# 1. Reconstruct predictions from ground-truth concepts

preparePerfectConcepts <- function(data) {
  
  data <- data |>
    filter(ExperimentalCondition == "InteractiveConcepts")
  
  for (i in 1:6) {
    groundTruth <- data[[paste0("Feature", i, "_GT")]]
    stopifnot(all(is.na(groundTruth) | groundTruth %in% c(0, 1)))
    original <- data[[paste0("Feature", i, "_Detected")]]
    data[[paste0("UserFeature", i)]] <- if_else(
      (original > 0) == (groundTruth == 1),
      original,
      2 * groundTruth - 1
    )
  }
  
  data
}

perfectEmail <- preparePerfectConcepts(icEmail) |>
  mutate(
    UserScore =
      -1.469 * UserFeature1
    -1.318 * UserFeature2
    -1.652 * UserFeature3
    +0.429 * UserFeature4
    +0.605 * UserFeature5
    +0.400 * UserFeature6,
    
    ModelAnswer_PerfectUser = as.integer(UserScore <= 0),
    ModelAnswerCorrect_PerfectUser = as.integer(
      ModelAnswer_PerfectUser == CorrectAnswer
    )
  )

perfectImage <- preparePerfectConcepts(icImage) |>
  mutate(
    UserScore =
      -0.70998989 * UserFeature1
    -0.70998989 * UserFeature2
    -0.70998989 * UserFeature3
    +0.70998989 * UserFeature4
    +0.70998989 * UserFeature5
    +0.70998989 * UserFeature6,
    
    ModelAnswer_PerfectUser = as.integer(UserScore > 0),
    ModelAnswerCorrect_PerfectUser = as.integer(
      ModelAnswer_PerfectUser == CorrectAnswer
    )
  )

perfectEmail |> 
  group_by(ID) |> 
  summarise(PerfectUser = mean(ModelAnswerCorrect_PerfectUser == 1)) |> ungroup() |> 
  summarise(
    M = mean(PerfectUser),
    SD = sd(PerfectUser)
  )

perfectImage |> 
  group_by(ID) |> 
  summarise(PerfectUser = mean(ModelAnswerCorrect_PerfectUser == 1)) |> ungroup() |> 
  summarise(
    M = mean(PerfectUser),
    SD = sd(PerfectUser)
  )
  

# ******** CONFIDENCE ******** ----

# Emails experiment ----

dataEmail_Long$Confidence_Adjusted = as.factor(dataEmail_Long$Confidence_Adjusted)
dataEmail_Long$ExperimentalCondition = as.factor(dataEmail_Long$ExperimentalCondition)

contrasts(dataEmail_Long$ExperimentalCondition) = contr.sum(4)/2

clmmConfidence_Email <- clmm(Confidence_Adjusted ~ ExperimentalCondition + (1 | ID) + (1 | StimID),
                       data = dataEmail_Long, 
                       link = "logit")

summary(clmmConfidence_Email)
joint_tests(clmmConfidence_Email)

comparisonsEmail <- emmeans(clmmConfidence_Email, pairwise~ExperimentalCondition, type = "latent", adjust = "bonferroni")

summary(
  comparisonsEmail$contrasts,
  infer = c(TRUE, TRUE),  # confidence intervals and tests
  type = "response",
  level = 0.95,
  adjust = "bonferroni"
)

dataEmail_Long |>
  group_by(ExperimentalCondition) |>
  summarise(
    Confidence = mean(as.numeric(as.character(Confidence_Adjusted))),
    Median = median(as.numeric(as.character(Confidence_Adjusted))),
    SD = sd(as.numeric(as.character(Confidence_Adjusted))),
    .groups = "drop")


# Image experiment ----

dataImage_Long$Confidence_Adjusted = as.factor(dataImage_Long$Confidence_Adjusted)
dataImage_Long$ExperimentalCondition = as.factor(dataImage_Long$ExperimentalCondition)

contrasts(dataImage_Long$ExperimentalCondition) = contr.sum(4)/2

clmmConfidence_Image <- clmm(Confidence_Adjusted ~ ExperimentalCondition + (1 | ID) + (1 | StimID),
                       data = dataImage_Long, 
                       link = "logit")

summary(clmmConfidence_Image)
joint_tests(clmmConfidence_Image)

comparisonsImage <- emmeans(clmmConfidence_Image, pairwise~ExperimentalCondition, type = "latent", adjust = "bonferroni")

summary(
  comparisonsImage$contrasts,
  infer = c(TRUE, TRUE),  # confidence intervals and tests
  type = "response",
  level = 0.95,
  adjust = "bonferroni"
)

dataImage_Long |>
  group_by(ExperimentalCondition) |>
  summarise(
    Confidence = mean(as.numeric(as.character(Confidence_Adjusted))),
    Median = median(as.numeric(as.character(Confidence_Adjusted))),
    SD = sd(as.numeric(as.character(Confidence_Adjusted))),
    .groups = "drop")



# ******** TRUST ******** ----

# Email experiment ----

dataEmail_WithoutNoSupport <- dataEmail_Wide |> filter(ExperimentalCondition != "NoSupport") |> droplevels() 

dataEmail_WithoutNoSupport |> 
  group_by(ExperimentalCondition) |> 
  summarise(
    Median = median(TrustIndex),
    Mean = mean(TrustIndex),
    SD = sd(TrustIndex)
  )

kruskal.test(TrustIndex ~ ExperimentalCondition, data = dataEmail_WithoutNoSupport)


# Image experiment ----

dataImage_WithoutNoSupport <- dataImage_Wide |> filter(ExperimentalCondition != "NoSupport") |> droplevels() 

dataImage_WithoutNoSupport |> 
  group_by(ExperimentalCondition) |> 
  summarise(
    Median = median(TrustIndex),
    Mean = mean(TrustIndex),
    SD = sd(TrustIndex)
  )

kruskal.test(TrustIndex ~ ExperimentalCondition, data = dataImage_WithoutNoSupport)

