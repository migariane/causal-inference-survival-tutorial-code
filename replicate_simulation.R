## =============================================================================
##  Replication study (Box 17): Table 5 and the data behind Figure 2
##
##  Each replicate draws a fresh cohort from the data-generating process of
##  Box 1 and refits every estimator, so the spread of the estimates across
##  replicates is the sampling distribution of each method.  Replicates are
##  independent, so they are run in parallel.
##
##  Runtime: about 31 s per cohort on one core, so 200 cohorts take roughly
##  26 minutes on 4 cores and 13 minutes on 8 (34 minutes on 3).
##
##  WHY REPLICATE AT ALL?
##  ----------------------
##  causal_survival_tutorial.R runs every estimator on ONE simulated cohort
##  (Boxes 1-16, Table 4). That tells you each estimator's result in that
##  one sample, but not whether a difference between two estimators is a
##  real, systematic difference or just noise from that particular random
##  draw. The only way to tell bias (a systematic, repeatable error) apart
##  from sampling variability (noise that would look different with a
##  different random cohort) is to repeat the WHOLE analysis -- draw a new
##  cohort, refit every model from scratch -- many times, and look at the
##  resulting distribution of estimates for each method. That is exactly
##  what this script does: it is a Monte Carlo simulation study, and
##  Table 5 is its output.
## =============================================================================
suppressMessages({library(survival); library(survtmle); library(SuperLearner)})

tau <- 5; shape <- 1.25; K <- 10
edges <- seq(0, tau, length.out = K + 1)
W  <- c("age", "sex", "dep", "stage", "comorb", "emerg", "screen")
fW <- paste(W, collapse = " + ")
SL.lib <- c("SL.mean", "SL.glm", "SL.earth")

## --- The data-generating process, identical to Box 1 -------------------------
## (See causal_survival_tutorial.R for the line-by-line explanation of why
## the DGP is built this way -- the "one uniform draw U gives both potential
## outcomes T0/T1" trick, the quadratic age/comorbidity structure in
## treatment assignment, etc. It is copied here rather than sourced from the
## other file so that this script can run completely on its own.)
sim_data <- function(n = 2000, seed = 2026) {
  set.seed(seed)
  age    <- round(pmin(pmax(rnorm(n, 68, 11), 40), 90))
  agec   <- (age - 68) / 10
  sex    <- rbinom(n, 1, 0.54)
  dep    <- sample(1:5, n, TRUE, c(.18, .19, .20, .21, .22))
  depc   <- dep - 3
  screen <- rbinom(n, 1, plogis(-0.9 - 0.25 * depc - 0.30 * agec))
  stage  <- 1 + rbinom(n, 3, plogis(-0.35 + 0.18 * depc - 0.80 * screen + 0.10 * agec))
  comorb <- rbinom(n, 2, plogis(-1.00 + 0.45 * agec + 0.18 * depc))
  emerg  <- rbinom(n, 1, plogis(-1.60 + 0.30 * depc + 0.45 * (stage - 2.5) + 0.25 * agec))
  lpA <- 1.10 - 0.60 * agec - 0.35 * agec^2 - 0.45 * comorb - 0.25 * depc -
         0.85 * emerg + 0.40 * screen - 0.25 * (stage - 2.5) - 0.30 * agec * comorb
  A <- rbinom(n, 1, plogis(lpA))
  lrate <- log(0.085) + 0.55 * (stage - 1) + 0.35 * agec + 0.15 * agec^2 +
           0.30 * comorb + 0.12 * depc + 0.30 * emerg - 0.15 * screen
  bA   <- -(0.80 - 0.15 * (stage - 1))
  lam0 <- exp(lrate); lam1 <- exp(lrate + bA)
  U  <- runif(n)                                 # same U -> both potential outcomes
  T0 <- (-log(U) / lam0)^(1 / shape); T1 <- (-log(U) / lam1)^(1 / shape)
  Tobs <- ifelse(A == 1, T1, T0)
  C <- rexp(n, rate = 0.07 * exp(0.20 * depc + 0.15 * agec))
  data.frame(age, sex, dep, stage, comorb, emerg, screen, A,
             time = pmin(Tobs, C, tau), event = as.integer(Tobs <= C & Tobs <= tau),
             cens_time = pmin(C, tau), cens_event = as.integer(C < pmin(Tobs, tau)),
             lam0 = lam0, lam1 = lam1)
}

## --- Helpers, as in Box 2 ----------------------------------------------------
km <- function(time, event) {
  f <- survfit(Surv(time, event) ~ 1); list(time = c(0, f$time), surv = c(1, f$surv))
}
rmst <- function(x) sum(diff(c(x$time, tau)) * head(c(x$surv, tail(x$surv, 1)), -1))
# g-formula (discrete time) and both TMLEs report survival on a coarse K = 10 grid
# approximating continuous decline; the left-Riemann rmst() above overstates area
# under that approximation. Use the trapezoid rule for those three curves instead.
# Requires time to reach tau exactly, unlike rmst(), which extends to tau explicitly.
rmst_trap <- function(x) {
  stopifnot(isTRUE(all.equal(tail(x$time, 1), tau)))
  sum(diff(x$time) * (head(x$surv, -1) + tail(x$surv, -1)) / 2)
}
S_at <- function(x, t) approx(x$time, x$surv, xout = t, method = "constant", rule = 2)$y

## --- One cohort: the six estimators of Boxes 2-12 ----------------------------
## analyse_cohort(seed) is causal_survival_tutorial.R's Boxes 2-12 compressed
## into a single function: draw ONE cohort with the given seed, fit all six
## estimators on it, and return a short summary (not the whole fitted models
## -- keeping only what Table 5 and Figure 2 need is what makes it feasible
## to call this function 200 times and keep every result in memory).
analyse_cohort <- function(seed) {
  d <- sim_data(seed = seed); n <- nrow(d)

  ## (1) Naive Kaplan-Meier -- the confounded, unadjusted comparison
  naive <- list(km(d$time[d$A == 0], d$event[d$A == 0]),
                km(d$time[d$A == 1], d$event[d$A == 1]))

  ## (2) IPTW + IPCW, stabilized weights truncated at the 99th percentile
  ps   <- glm(reformulate(W, response = "A"), family = binomial, data = d)
  pA   <- mean(d$A)
  d$w_a <- ifelse(d$A == 1, pA / fitted(ps), (1 - pA) / (1 - fitted(ps)))
  d$w_a <- pmin(d$w_a, quantile(d$w_a, 0.99))
  cens <- coxph(reformulate(W, response = "Surv(cens_time, cens_event)"), data = d)
  bh   <- basehaz(cens, centered = FALSE)
  lp_c <- predict(cens, type = "lp", reference = "zero")
  G <- function(t) exp(-approx(bh$time, bh$hazard, xout = t, rule = 2)$y * exp(lp_c))
  wkm <- function(a) {                            # weighted Kaplan-Meier, as in Box 6
    idx <- which(d$A == a); tt <- sort(unique(d$time[idx][d$event[idx] == 1]))
    S <- 1; out_t <- 0; out_s <- 1
    for (t in tt) {
      w <- d$w_a[idx] / pmax(G(t)[idx], 0.05); w[d$time[idx] < t] <- 0
      S <- S * (1 - sum(w[d$time[idx] == t & d$event[idx] == 1]) / sum(w))
      out_t <- c(out_t, t); out_s <- c(out_s, S)
    }
    list(time = out_t, surv = out_s)
  }
  iptw <- list(wkm(0), wkm(1))

  ## (3) g-formula with a Cox model, as in Box 7
  cox_fit <- coxph(reformulate(c("A", W), response = "Surv(time, event)"), data = d)
  bhf  <- basehaz(cox_fit, centered = FALSE); grid <- seq(0, tau, 0.05)
  gf <- function(a) {
    H0 <- approx(bhf$time, bhf$hazard, xout = grid[-1], rule = 2)$y
    nd <- d; nd$A <- a                            # the counterfactual intervention
    lp <- predict(cox_fit, newdata = nd, type = "lp", reference = "zero")
    list(time = grid, surv = c(1, vapply(H0, function(h) mean(exp(-exp(lp) * h)), 1)))
  }
  gcox <- list(gf(0), gf(1))

  ## (4) Discrete-time g-formula on person-interval data, as in Boxes 8-9
  long <- do.call(rbind, lapply(seq_len(K), function(m) {
    r <- which(d$time > edges[m])
    cbind(data.frame(id = r, m = m, A = d$A[r]), d[r, W],
          y_event = as.integer(d$event[r] == 1 & d$time[r] <= edges[m + 1]))
  }))
  haz <- glm(reformulate(c("A", W, "factor(m)"), response = "y_event"),
             family = binomial, data = long)
  gform_dt <- function(a) {
    S <- rep(1, n); out <- numeric(K)
    for (m in seq_len(K)) {
      S <- S * (1 - predict(haz, newdata = cbind(data.frame(A = a, m = m), d[, W]),
                            type = "response"))
      out[m] <- mean(S)
    }
    list(time = c(0, edges[-1]), surv = c(1, out))
  }
  gdt <- list(gform_dt(0), gform_dt(1))

  ## (5) and (6) TMLE with survtmle: parametric, then Super Learner, as in Boxes 10-12
  d$k_obs <- pmin(pmax(1L, findInterval(d$time, edges, rightmost.closed = TRUE)), K)
  tmle_curve <- function(fit, sl) {
    nuis <- if (sl) list(SL.trt = fit$trtMod, SL.ftime = fit$ftimeMod,
                         SL.ctime = fit$ctimeMod)
            else    list(glm.trt = fit$trtMod, glm.ftime = fit$ftimeMod,
                         glm.ctime = fit$ctimeMod)
    S <- sapply(seq_len(K), function(t) 1 - suppressWarnings(do.call(survtmle, c(
      list(ftime = d$k_obs, ftype = d$event, trt = d$A, adjustVars = d[, W],
           method = "hazard", t0 = t), nuis)))$est[, 1])
    list(list(time = c(0, edges[-1]), surv = c(1, S[1, ])),
         list(time = c(0, edges[-1]), surv = c(1, S[2, ])))
  }
  f_glm <- suppressWarnings(survtmle(
    ftime = d$k_obs, ftype = d$event, trt = d$A, adjustVars = d[, W],
    glm.trt = fW, glm.ftime = paste("trt +", fW, "+ t"),
    glm.ctime = paste("trt +", fW, "+ t"), method = "hazard", t0 = K,
    returnModels = TRUE))
  f_sl <- suppressWarnings(survtmle(
    ftime = d$k_obs, ftype = d$event, trt = d$A, adjustVars = d[, W],
    SL.trt = SL.lib, SL.ftime = SL.lib, SL.ctime = SL.lib, method = "hazard",
    t0 = K, returnModels = TRUE))
  tmle    <- tmle_curve(f_glm, sl = FALSE)
  tmle_sl <- tmle_curve(f_sl,  sl = TRUE)

  ## --- Collect: RMST difference, survival at 3 years, curves on the grid ----
  all <- list("Naive Kaplan-Meier" = naive, "IPTW + IPCW" = iptw,
              "g-formula (Cox)" = gcox, "g-formula (discrete time)" = gdt,
              "TMLE (survtmle)" = tmle, "TMLE (survtmle + SL)" = tmle_sl)
  se_diff <- function(f) sqrt(f$var[1, 1] + f$var[2, 2] - 2 * f$var[1, 2])
  discrete_curve <- c("g-formula (discrete time)", "TMLE (survtmle)",
                      "TMLE (survtmle + SL)")       # coarse K-grid: use trapezoid
  stopifnot(all(discrete_curve %in% names(all)))  # catch a renamed/typo'd method:
                                                 # fail loudly here rather than
                                                 # silently defaulting to the wrong
                                                 # (left-Riemann) integration rule
  list(seed  = seed,
       # dRMST: the headline number -- each method's estimated RMST difference
       # IN THIS ONE COHORT. Across 200 calls to analyse_cohort(), the spread
       # of this number for a given method is exactly what Table 5's "SD"
       # column reports.
       dRMST = sapply(names(all), function(nm) {
         x <- all[[nm]]; f <- if (nm %in% discrete_curve) rmst_trap else rmst
         f(x[[2]]) - f(x[[1]])
       }),
       # S0/S1: each method's survival curve, evaluated on the same fixed
       # `edges` grid for every method and every replicate (not just each
       # method's own native grid). This is what makes it possible to AVERAGE
       # curves across the 200 replicates in figures.R -- Figure 2's Panel A
       # is literally colMeans() of this S0/S1 matrix across replicates.
       S0    = t(sapply(all, function(x) S_at(x[[1]], edges))),  # curves for Fig 2A
       S1    = t(sapply(all, function(x) S_at(x[[2]], edges))),
       ## truth in this cohort, and the 5-year survival difference with its SE
       truth = c(rmst_true(d$lam1) - rmst_true(d$lam0),
                 S_true(d$lam1, 5) - S_true(d$lam0, 5)),
       # d5/se5: the 5-year survival difference and its influence-curve
       # standard error, for BOTH TMLE variants (glm = parametric, sl = Super
       # Learner), reused below to check 95% CI coverage -- the fraction of
       # replicates whose interval actually contains the true value, which
       # should be close to 95% for a well-calibrated estimator and is
       # the single most direct way to tell "biased" apart from "biased AND
       # overconfident."
       d5    = c(glm = (1 - f_glm$est[[2, 1]]) - (1 - f_glm$est[[1, 1]]),
                 sl  = (1 - f_sl$est[[2, 1]])  - (1 - f_sl$est[[1, 1]])),
       se5   = c(glm = se_diff(f_glm), sl = se_diff(f_sl)))
}

## --- The truth, in closed form (Box 16) --------------------------------------
S_true    <- function(lam, t) mean(exp(-lam * t^shape))
rmst_true <- function(lam) mean(lam^(-1 / shape) * gamma(1 + 1 / shape) *
                                 pgamma(lam * tau^shape, shape = 1 / shape))

## --- Run the replicates in parallel ------------------------------------------
## Each of the B = 200 calls to analyse_cohort() is completely independent of
## every other (different seed, fresh data, fresh model fits), which is
## exactly the condition that makes a problem "embarrassingly parallel":
## parallel::mclapply() runs them across multiple CPU cores at once by
## forking the current R process (Linux/macOS only -- there is no Windows
## equivalent of mclapply; see ?parallel::makeCluster for a cross-platform
## alternative). This is the main thing that makes 200 replicates, each
## costing ~31 seconds of model-fitting, finish in minutes rather than hours.
B      <- 200
seeds  <- 1000 + seq_len(B)                      # a distinct, reproducible seed per
                                                 # replicate -- re-running this script
                                                 # regenerates the exact same 200 cohorts
ncores <- max(1L, parallel::detectCores() - 1L)  # mclapply forks: Linux and macOS
cat("Running", B, "cohorts on", ncores, "cores\n")
t_start <- Sys.time()
res    <- parallel::mclapply(seeds, analyse_cohort, mc.cores = ncores)
cat("Elapsed:", round(difftime(Sys.time(), t_start, units = "mins"), 1), "minutes\n")
ok  <- !sapply(res, inherits, "try-error"); res <- res[ok]   # drop any replicate where
                                                 # a model failed to converge, rather
                                                 # than letting one bad seed crash the
                                                 # whole 200-cohort summary

## --- Table 5 -----------------------------------------------------------------
## This is the heart of a Monte Carlo simulation study -- turning 200
## per-cohort estimates per method into the standard performance summary:
##   Mean  -- the average estimate across replicates, for each method
##   Bias  -- Mean minus the TRUE value (known because this is simulated
##            data); a method with bias near 0 is, on average, estimating
##            the right thing
##   SD    -- the standard deviation of the estimate ACROSS replicates, i.e.
##            how much the estimate would bounce around from one dataset to
##            another of the same size -- this is what "no information in a
##            single cohort's comparison" (quoted in the manuscript) refers
##            to: if SD is 0.08 and two methods differ by 0.03 in ONE
##            cohort, that difference is well within noise
##   RMSE  -- root mean squared error, sqrt(Bias^2 + SD^2) combining both
##            systematic error and noise into one number; the estimator you
##            would prefer, all else equal, is whichever has the smallest RMSE
##   MCSE  -- Monte Carlo standard error of the MEAN estimate itself (not of
##            a single replicate): because Table 5 is built from only 200
##            replicates, the reported Bias has its own uncertainty, and
##            MCSE quantifies it (SD / sqrt(200)) -- a small MCSE means you
##            can trust the Bias column to two or three decimal places;
##            without it, you cannot tell "Method A is less biased than
##            Method B" from "these two Bias numbers are both consistent
##            with the same noisy estimate."
pop   <- sim_data(n = 4e5, seed = 99)            # population value of the estimand
truth <- rmst_true(pop$lam1) - rmst_true(pop$lam0)
est   <- t(sapply(res, `[[`, "dRMST"))           # replicates x methods
table5 <- data.frame(Mean = colMeans(est),
                     Bias = colMeans(est) - truth,
                     SD   = apply(est, 2, sd),
                     RMSE = sqrt(colMeans((est - truth)^2)),
                     MCSE = apply(est, 2, sd) / sqrt(nrow(est)))
cat("\nPopulation RMST difference:", round(truth, 4), "years\n")
print(round(table5, 3))

## --- Coverage of the 95% CI for the 5-year survival difference ---------------
## "Coverage" is the fraction of replicates whose 95% confidence interval
## (estimate +/- 1.96 x SE) actually contains the TRUE value. For a
## correctly calibrated 95% interval, this should be close to 0.95 across
## many replicates BY DEFINITION of what "95% confidence" means. A coverage
## well below 0.95 (e.g. 0.87) means the method's reported standard errors
## are too small -- it is not just biased, it is CONFIDENTLY biased, which
## is a more serious practical problem than bias alone (a reader trusts a
## narrow interval more, not less).
d5   <- t(sapply(res, `[[`, "d5")); se5 <- t(sapply(res, `[[`, "se5"))
tru5 <- S_true(pop$lam1, 5) - S_true(pop$lam0, 5)
cover <- colMeans(abs(d5 - tru5) <= 1.96 * se5)
cat("\n5-year survival difference: truth", round(tru5, 3),
    "| coverage", paste(names(cover), round(cover, 3), collapse = "  "), "\n")

## Save EVERY replicate's raw results (res), not just the summary table: if
## you want a different metric later (a different quantile, a different
## estimand, a diagnostic plot), you need the per-replicate values, not just
## Table 5's aggregates -- those can always be recomputed from this object,
## but never recovered from the summary alone.
saveRDS(list(res = res, table5 = table5, truth = truth, tru5 = tru5,
             cover = cover, edges = edges, pop_lam0 = pop$lam0, pop_lam1 = pop$lam1),
        "sim_results.rds")
