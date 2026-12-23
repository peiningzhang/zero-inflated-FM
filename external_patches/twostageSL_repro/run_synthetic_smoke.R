#!/usr/bin/env Rscript
# Minimal synthetic example from twostageSL README (validates package install).

suppressPackageStartupMessages(library(twostageSL))

set.seed(121)
n <- 1000
p <- 5
X <- data.frame(matrix(rnorm(n * p), nrow = n, ncol = p))
colnames(X) <- paste0("X", seq_len(p))
prob <- plogis(1 + X[, 1] + X[, 2] + X[, 1] * X[, 2])
g <- rbinom(n, 1, prob)
Y <- ifelse(g == 0, 0, 10 + X[, 1] + sqrt(abs(X[, 2] * X[, 3])) + X[, 2] - X[, 3] + rnorm(n))

m <- 100
newX <- data.frame(matrix(rnorm(m * p), nrow = m, ncol = p))
colnames(newX) <- paste0("X", seq_len(p))

lib2 <- list(stage1 = c("SL.mean", "SL.glm"), stage2 = c("SL.mean", "SL.glm", "SL.coxph"))
lib1 <- c("SL.mean", "SL.glm")

fit <- twostageSL(
  Y = Y, X = X, newX = newX,
  library.2stage = lib2,
  library.1stage = lib1,
  twostage = TRUE,
  family.1 = binomial,
  family.2 = gaussian,
  family.single = gaussian,
  cvControl = list(V = 3)
)

cat("Synthetic smoke OK.\n")
cat("Non-zero SL coefs:", sum(fit$coef != 0), "\n")
cat("Pred range:", range(fit$SL.predict), "\n")
