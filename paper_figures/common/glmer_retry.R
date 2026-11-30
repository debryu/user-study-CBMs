# glmer() that retries a fit that stops with an error.
#
# The paper's GLMMs are fitted with lme4 1.1-35.5 / emmeans 1.10.4 (the collaborators' versions,
# see ../environment-r.yml). Built from source on this machine, that lme4 sometimes stops a fit with
# "Downdated VtV is not positive definite" and, rerun on identical data, completes it: the failure
# is not reproducible, and every completed fit gives the same estimates to all printed digits. So a
# failed fit is retried; a fit that keeps failing still stops the script.
glmer <- function(..., .tries = 25) {
  for (i in seq_len(.tries)) {
    r <- tryCatch(lme4::glmer(...), error = function(e) e)
    if (!inherits(r, "error")) return(r)
  }
  stop(r)
}
