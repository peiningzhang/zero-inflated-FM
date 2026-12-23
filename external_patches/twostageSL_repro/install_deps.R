#!/usr/bin/env Rscript
# Optional: install missing CRAN packages into the active R library.
# On this HPC, prefer: conda install -p .../envs/tabcascade -c conda-forge r-superlearner ...

pkgs <- c(
  "SuperLearner", "glmnet", "earth", "randomForest", "gbm", "e1071", "caret",
  "flexsurv", "survival", "quantreg", "sandwich", "moments", "pscl", "VGAM",
  "cplm", "quadprog", "mgcv", "Rdpack"
)
miss <- pkgs[!vapply(pkgs, requireNamespace, quietly = TRUE, FUN.VALUE = logical(1))]
if (length(miss) == 0) {
  message("All dependencies already installed.")
  quit(status = 0)
}
message("Installing: ", paste(miss, collapse = ", "))
install.packages(miss, repos = "https://cloud.r-project.org")
quit(status = 0)
