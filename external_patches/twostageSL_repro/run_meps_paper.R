#!/usr/bin/env Rscript
# Reproduce MEPS 2016 (train) -> 2017 (test) analysis from Zhao et al. (2022).

parse_args <- function() {
  args <- commandArgs(trailingOnly = TRUE)
  quick <- "--quick" %in% args
  engine <- "paper"
  if ("--engine" %in% args) {
    i <- match("--engine", args)
    engine <- args[i + 1]
  }
  stage1_auc <- "--stage1-auc" %in% args
  list(quick = quick, engine = engine, stage1_auc = stage1_auc)
}

opts <- parse_args()
cmd <- commandArgs(trailingOnly = FALSE)
file_arg <- sub("^--file=", "", cmd[grep("^--file=", cmd)])
if (!length(file_arg)) {
  stop("Run with: Rscript repro/run_meps_paper.R")
}
ROOT <- normalizePath(file.path(dirname(file_arg), ".."), mustWork = TRUE)

MEPS_DIR <- file.path(ROOT, "paper_analysis", "MEPS data analysis")
train_path <- file.path(MEPS_DIR, "train.csv")
test_path <- file.path(MEPS_DIR, "test.csv")
if (!file.exists(train_path)) {
  stop("Missing ", train_path, ". Clone paper_analysis (Two-stage-SuperLearner).")
}

out_dir <- file.path(ROOT, "repro", "runs", format(Sys.time(), "%Y%m%d_%H%M%S"))
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

suppressPackageStartupMessages({
  library(quadprog)
  library(SuperLearner)
})

if (opts$engine == "paper") {
  source(file.path(MEPS_DIR, "Estimators.R"), local = FALSE)
  source(file.path(MEPS_DIR, "twostageSL.R"), local = FALSE)
} else if (opts$engine == "package") {
  suppressPackageStartupMessages(library(twostageSL))
} else {
  stop("Unknown --engine: ", opts$engine)
}

read_meps_csv <- function(path) {
  df <- read.csv(path, check.names = FALSE)
  # test.csv was saved with row.names -> leading blank column
  if (names(df)[1] %in% c("", "X")) {
    df <- df[, -1L, drop = FALSE]
  }
  df
}

train <- read_meps_csv(train_path)
test <- read_meps_csv(test_path)
y_train <- train$TOTEXP
y_test <- test$TOTEXP
x_train <- train[, -c(1L, which(names(train) == "TOTEXP"))]
x_test <- test[, -c(1L, which(names(test) == "TOTEXP"))]

if (opts$quick) {
  lib2 <- list(
    stage1 = c("SL.glm", "SL.glmnet"),
    stage2 = c("SL.smearglm", "SL.glm.gamma", "SL.coxph")
  )
  if (opts$engine == "paper") {
    lib2 <- list(
      stage1 = c("SL.glm", "SL.glmnet"),
      stage2 = c("SL.logOLS.smear", "SL.gammaLogGLM", "SL.coxph")
    )
  }
  lib1 <- c("SL.mean", "SL.glm", "SL.glmnet")
  vfold <- 2L
} else {
  if (opts$engine == "paper") {
    lib2 <- list(
      stage1 = c("SL.glm", "SL.rf.caret1", "SL.glmnet"),
      stage2 = c(
        "SL.logOLS.smear", "SL.gammaLogGLM", "SL.gammaIdentityGLM",
        "SL.manningGLM", "SL.gengamma", "SL.coxph", "SL.wangZhou",
        "SL.gilleskie", "SL.rf.caret1", "SL.glmnet"
      )
    )
    lib1 <- c(
      "SL.mean", "SL.lm", "SL.zip", "SL.zinb", "SL.tobit",
      "SL.tweedie", "SL.rf.caret1", "SL.glmnet"
    )
  } else {
    lib2 <- list(
      stage1 = c("SL.glm", "SL.glmnet", "SL.randomForest"),
      stage2 = c(
        "SL.smearglm", "SL.glm.gaussianlog", "SL.glm.gammaid",
        "SL.glm.manning", "SL.flexsurv.gengamma", "SL.coxph", "SL.wang",
        "SL.gilleskie", "SL.glmnet", "SL.randomForest"
      )
    )
    lib1 <- c("SL.mean", "SL.glm", "SL.glmnet", "SL.randomForest")
  }
  vfold <- 2L  # paper MEPS.R uses V=2 for outer SL; inner CV in twostageSL
}

cat("Engine:", opts$engine, "| quick:", opts$quick, "| V:", vfold, "\n")
cat("Train n:", nrow(train), " Test n:", nrow(test), "\n")

t0 <- proc.time()
fit <- twostageSL(
  Y = y_train,
  X = x_train,
  newX = x_test,
  library.2stage = lib2,
  library.1stage = lib1,
  twostage = TRUE,
  family.1 = binomial,
  family.2 = gaussian,
  family.single = gaussian,
  cvControl = list(V = vfold),
  verbose = TRUE
)
elapsed <- (proc.time() - t0)[["elapsed"]]

pred_sl <- fit$SL.predict
mse_sl <- mean((y_test - pred_sl)^2)
mae_sl <- mean(abs(y_test - pred_sl))
r2_sl <- 1 - mse_sl / var(y_test)

# One-stage SL from Z matrix (paper MEPS.R)
z1_cols <- grep("^Single:", colnames(fit$library.predict), value = FALSE)
if (length(z1_cols) == 0) {
  # fallback: last ncol = length(lib1)
  n1 <- length(lib1)
  z1 <- fit$Z[, seq_len(ncol(fit$Z) - n1 + 1L, length.out = n1), drop = FALSE]
  predY.onestage <- fit$library.predict[, seq_len(ncol(fit$library.predict) - n1 + 1L, length.out = n1), drop = FALSE]
  onestagename <- colnames(predY.onestage)
} else {
  n1 <- length(lib1)
  idx <- (ncol(fit$library.predict) - n1 + 1L):ncol(fit$library.predict)
  predY.onestage <- fit$library.predict[, idx, drop = FALSE]
  onestagename <- colnames(predY.onestage)
  z1 <- fit$Z[, idx, drop = FALSE]
}

getCoef <- method.CC_LS.scale()$computeCoef(
  Z = z1, Y = y_train, libraryNames = onestagename, verbose = FALSE
)
onestage.pred <- fit$method$computePred(
  predY = predY.onestage, coef = getCoef$coef, control = fit$control
)
mse_1 <- mean((y_test - onestage.pred)^2)
mae_1 <- mean(abs(y_test - onestage.pred))

discrete.pred <- fit$library.predict[, which.min(fit$cvRisk), drop = TRUE]
mse_d <- mean((y_test - discrete.pred)^2)

metrics <- list(
  engine = opts$engine,
  quick = opts$quick,
  train_n = nrow(train),
  test_n = nrow(test),
  zero_frac_train = mean(y_train == 0),
  zero_frac_test = mean(y_test == 0),
  elapsed_sec = elapsed,
  two_stage = list(mse = mse_sl, mae = mae_sl, r2 = r2_sl),
  one_stage = list(mse = mse_1, mae = mae_1),
  discrete = list(mse = mse_d),
  coef = as.list(fit$coef)
)

if (opts$stage1_auc && requireNamespace("pROC", quietly = TRUE)) {
  p_pos <- fit$library.predict[, 1]
  metrics$stage1_auc_proxy <- as.numeric(pROC::auc(pROC::roc(y_test > 0, p_pos)))
}

write.csv(data.frame(algorithm = names(fit$coef), coef = as.numeric(fit$coef)),
          file.path(out_dir, "coef.csv"), row.names = FALSE)

if (requireNamespace("jsonlite", quietly = TRUE)) {
  jsonlite::write_json(metrics, file.path(out_dir, "metrics.json"), auto_unbox = TRUE, pretty = TRUE)
} else {
  saveRDS(metrics, file.path(out_dir, "metrics.rds"))
}

cat("\n=== Test metrics (dollars) ===\n")
cat(sprintf("Two-stage SL  MSE=%.0f  MAE=%.0f  R2=%.4f\n", mse_sl, mae_sl, r2_sl))
cat(sprintf("One-stage SL  MSE=%.0f  MAE=%.0f\n", mse_1, mae_1))
cat(sprintf("Discrete SL   MSE=%.0f\n", mse_d))
cat("Wrote:", out_dir, "\n")
