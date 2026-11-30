# ******** PREPARE R SESSION ******** ----

# This part is heavily based on the scripts for the analyses of Sebben & Ullrich (2021).
# Can conditionals explain explanations? A modus ponens model of B because A. Cognition
# See for example https://osf.io/wnczr/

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

# Detach and unload packages ----
if(!is.null(sessionInfo()$otherPkgs)){
  invisible(lapply(paste('package:', names(sessionInfo()$otherPkgs), sep = ""), 
                   detach, character.only = T, unload = T))
}

# Download and install missing packages ----
requiredPackages <- c(
  
  # Import, transform and write dataset
  "rio",
  
  # Handle dataset
  "dplyr",
  
  # LMM
  "lme4",
  "lmerTest",
  "car",
  
  # Sample size
  "simr"
)

missingPackages <- requiredPackages[!requiredPackages 
                                    %in% installed.packages()[ ,"Package"]]

if(length(missingPackages) > 0){
  install.packages(missingPackages)
}

# Load required packages ----
invisible(lapply(requiredPackages, require, character.only = T))

# Set working directory to source file location ----
setwd(dirname(rstudioapi::getActiveDocumentContext()$path)) 

# Set seed to ensure replicability of the results ----
set.seed(1234)



# ******** Results ******** ----

# To see the results without running the full script, uncomment the following line (remove #) and run them

# load("SensitivityAnalysis_Image.RData")
# resultsSampleSize

# Effect sizes considered: seq(0, 1.20, by = 0.10)

# ******** IMPORT DATASET AND RUN LMM ******** ----

remove(list = ls())

# Import dataset ----
dataLMM <- as.data.frame(import("dataImage_Long.csv"))     #as.data.frame to avoid random firing of "Unknown or uninitialised column" warnings

dataLMM$ExperimentalCondition = factor(dataLMM$ExperimentalCondition, levels = c("LabelOnly",
                                                                     "NonInteractiveConcepts",
                                                                     "InteractiveConcepts",
                                                                     "NoSupport"))

# # Set deviation (aka effect) coding (for tips on interpretation, see
# # https://stats.oarc.ucla.edu/other/mult-pkg/faq/general/faq-how-do-i-interpret-the-coefficients-of-an-effect-coded-variable-involved-in-an-interaction-in-a-regression-model/#effect-coding-for-categorical-predictors-with-3-or-more-levels)
contrasts(dataLMM$ExperimentalCondition) = contr.sum(4)/2



# LMM ----
LMM_Victim <- glmer(ParticipantAnswerCorrect ~ ExperimentalCondition + (1 | ID) + (1 | StimID),
                    data = dataLMM,
                    family = binomial(link="logit"),
                    control = glmerControl(optimizer = "bobyqa"),
                    nAGQ = 1)

results <- summary(LMM_Victim)
randomEffects <- summary(LMM_Victim)$varcor




# ******** Sample Size Estimation ******** ----


sensitivityAnalysis <- function(nRepetitions, possibleEffectSize, seed){
  
  powerResults = vector(length = length(possibleEffectSize)[1])

  for(i in 1:length(possibleEffectSize)){
    
    pValuesRepository = vector(length = nRepetitions[1])
    
    for(o in 1:nRepetitions){
        
        #### ********** Model parameters ********** ####
        
        #### Specify beta coefficients for fixed effects ####
        
        # DV is blame attributed to the victim
        # Due to deviation coding, effects are interpreted as deviation from the mean effect across all the other conditions
        
        fixed_effects <-  c(
          results$coefficients[1, 1],
          results$coefficients[2, 1],
          results$coefficients[3, 1],
          possibleEffectSize[i]
          )
          
        
        #### Specify random intercept variance ####
        random_variance = list(results$varcor$ID[1], results$varcor$StimID[1]) # Random intercept for subject and story
        
        
        #### ********** Create model and dependent variable ********** ####
        # create GLMM
        artificial_glmer <- makeGlmer(formula = DV_Placeholder ~ ExperimentalCondition + (1 | ID) + (1 | StimID),
                                      family = binomial(link="logit"),
                                      fixef = fixed_effects,
                                      VarCorr = random_variance, 
                                      data = dataLMM)
        
        dataLMM$DV = artificial_glmer@resp$`.->y`

        
        #### ********** Power analysis ********** ####
        
        # Function to handle cases of failure to converge: if it happens, drop that result from the power computation
        
        handleFailureConverge <- function() {
          fitModel <- tryCatch(
            
            ########################################################
            # Try part: define the expression(s) you want to "try" #
            ########################################################
            
            {
              
              artificial_mixedModel <- glmer(DV ~ ExperimentalCondition + (1 | ID) + (1 | StimID),    # This gives the same results as Jamovi when factors coding = deviation for the categorical variables
                                             family = binomial(link="logit"),
                                             control = glmerControl(optimizer = "bobyqa"),
                                             data = dataLMM)
              
              pValuesRepository[o] <<- coef(summary(artificial_mixedModel))[4,4]
              
            },
            
            ########################################################################
            # Condition handler part: define how you want conditions to be handled #
            ########################################################################
            
            # Handler when a warning occurs:
            warning = function(cond) {
              message(paste("Warning was fired: value dropped from power computation"))
              pValuesRepository[o] <<- NaN
              
            },
            
            # Handler when an error occurs:
            error = function(cond) {
              message(paste("Error was fired: value dropped from power computation"))
              pValuesRepository[o] <<- NaN
            },
            
            
            ###############################################
            # Final part: define what should happen AFTER #
            # everything has been tried and/or handled    #
            ###############################################
            
            finally = {
              #message(paste("Proceeding to the next iteration"))
            }
          )    
          return(fitModel)
        }
        
        handleFailureConverge()
        print(paste0("o: ", o))
      }
      
    
      pValuesRepository <- na.omit(pValuesRepository)
      powerThisSample = sum(pValuesRepository < .05)/length(pValuesRepository)
      
      powerResults[i] = powerThisSample

      
      # Print these messages just to check progression of the simulation process
      print(paste0("i: ", i))
      print(paste0("Succesful iterations for this sample: ", length(pValuesRepository)))
      
    }
  
  
  powerResults
  
}



nRepetitions = 500
target <- "ExperimentalCondition3"
bObserved <- fixef(LMM_Victim)[target]
possibleEffectSize = sign(bObserved) * seq(0.10, 1.20, by = 0.10)
seed = 1234

resultsSampleSize <- sensitivityAnalysis(nRepetitions, possibleEffectSize, seed)
resultsSampleSize

save.image("SensitivityAnalysis_Image.RData")


