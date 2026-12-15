## =============================================================================
##  Causal inference for time-to-event outcomes -- tutorial code (Boxes 1-16)
##  Miguel Angel Luque-Fernandez, University of Granada
##
##  Run this file from top to bottom in one R session.  It reproduces every R
##  output box and Table 4 of the article.  Box 17 (the replication study
##  behind Table 5) is the script replicate_simulation.R, and Box 18 (the
##  figures) is figures.R; run them in that order afterwards.
##
##  The style is deliberately plain: base R plus four packages, short
##  functions, one idea per block, and a comment on anything not self-evident.
## =============================================================================

## ------------------------------- Box 1 --------------------------------
suppressMessages({
  library(survival); library(survtmle); library(SuperLearner); library(grf)
})

tau   <- 5      # horizon of the analysis: 5 years
shape <- 1.25   # Weibull shape of the event-time distribution
# The adjustment set: everything recorded at diagnosis.
W <- c("age", "sex", "dep", "stage", "comorb", "emerg", "screen")

# A colorectal cancer registry cohort with inequalities in access to treatment.
# A = guideline-concordant treatment (resection plus adjuvant chemotherapy).
sim_data <- function(n = 2000, seed = 2026) {
  set.seed(seed)
  age    <- round(pmin(pmax(rnorm(n, 68, 11), 40), 90))      # age at diagnosis
  agec   <- (age - 68) / 10                                  # centred, per decade
  sex    <- rbinom(n, 1, 0.54)                               # 1 = male
  dep    <- sample(1:5, n, TRUE, c(.18, .19, .20, .21, .22)) # deprivation quintile
  depc   <- dep - 3
  screen <- rbinom(n, 1, plogis(-0.9 - 0.25 * depc - 0.30 * agec))  # screened
  stage  <- 1 + rbinom(n, 3, plogis(-0.35 + 0.18 * depc -
                                    0.80 * screen + 0.10 * agec))
  comorb <- rbinom(n, 2, plogis(-1.00 + 0.45 * agec + 0.18 * depc))  # Charlson
  emerg  <- rbinom(n, 1, plogis(-1.60 + 0.30 * depc +          # emergency
                                0.45 * (stage - 2.5) + 0.25 * agec))
  # Older, sicker and more deprived patients are treated less; age enters as a
  # curve and interacts with comorbidity, so main terms are close but not correct.
  lpA <- 1.10 - 0.60 * agec - 0.35 * agec^2 - 0.45 * comorb - 0.25 * depc -
         0.85 * emerg + 0.40 * screen - 0.25 * (stage - 2.5) - 0.30 * agec * comorb
  A <- rbinom(n, 1, plogis(lpA))
  # Death: Weibull hazard; the benefit of treatment shrinks with stage.
  lrate <- log(0.085) + 0.55 * (stage - 1) + 0.35 * agec + 0.15 * agec^2 +
           0.30 * comorb + 0.12 * depc + 0.30 * emerg - 0.15 * screen
  bA   <- -(0.80 - 0.15 * (stage - 1))
  lam0 <- exp(lrate); lam1 <- exp(lrate + bA)   # rates if untreated and if treated
  U  <- runif(n)                                # one draw: both potential outcomes
  T0 <- (-log(U) / lam0)^(1 / shape)
  T1 <- (-log(U) / lam1)^(1 / shape)
  Tobs <- ifelse(A == 1, T1, T0)
  C <- rexp(n, rate = 0.07 * exp(0.20 * depc + 0.15 * agec))   # loss to follow-up
  data.frame(age, sex, dep, stage, comorb, emerg, screen, A,
             time  = pmin(Tobs, C, tau),
             event = as.integer(Tobs <= C & Tobs <= tau),
             cens_time  = pmin(C, tau),
             cens_event = as.integer(C < pmin(Tobs, tau)),
             lam0 = lam0, lam1 = lam1, T0 = T0, T1 = T1)
}
d <- sim_data()
n <- nrow(d)
table(treated = d$A,
      outcome = factor(d$event, 0:1, c("alive or censored", "death")))

## ------------------------------- Box 2 --------------------------------
km <- function(time, event) {                   # Kaplan-Meier curve as a list
  f <- survfit(Surv(time, event) ~ 1)
  list(time = c(0, f$time), surv = c(1, f$surv))
}
rmst <- function(x)                             # area under a step curve up to tau
  sum(diff(c(x$time, tau)) * head(c(x$surv, tail(x$surv, 1)), -1))
# The discrete-time g-formula and both TMLE fits report survival on a coarse
# K = 10 grid that approximates an underlying continuous decline; a left-Riemann
# sum (the "rmst" above, exact for the true step functions KM/IPTW/Cox return)
# overstates the area under that coarse approximation. Use the trapezoid rule
# for those three curves instead -- see quality_reports/manuscript_review_rmst_artifact.md.
rmst_trap <- function(x) sum(diff(x$time) * (head(x$surv, -1) + tail(x$surv, -1)) / 2)
S_at <- function(x, t) approx(x$time, x$surv, xout = t, method = "constant",
                              rule = 2)$y       # survival at a given time

naive1 <- km(d$time[d$A == 1], d$event[d$A == 1])
naive0 <- km(d$time[d$A == 0], d$event[d$A == 0])
round(c(S0_3 = S_at(naive0, 3), S1_3 = S_at(naive1, 3),
        dRMST = rmst(naive1) - rmst(naive0)), 3)

## ------------------------------- Box 3 --------------------------------
f_ps <- reformulate(W, response = "A")          # A ~ age + sex + ... + screen
ps   <- glm(f_ps, family = binomial, data = d)
d$ps <- fitted(ps)
pA   <- mean(d$A)                               # marginal probability of treatment
d$w_a <- ifelse(d$A == 1, pA / d$ps, (1 - pA) / (1 - d$ps))  # stabilized weights
d$w_a <- pmin(d$w_a, quantile(d$w_a, 0.99))     # truncate at the 99th percentile
ess  <- function(w) sum(w)^2 / sum(w^2)         # effective sample size
round(c(PS_min = min(d$ps), PS_max = max(d$ps), W_max = max(d$w_a),
        W_mean = mean(d$w_a), ESS = ess(d$w_a)), 2)

## ------------------------------- Box 4 --------------------------------
smd <- function(x, g, w = rep(1, length(x))) {  # standardized mean difference
  m1 <- weighted.mean(x[g == 1], w[g == 1])
  m0 <- weighted.mean(x[g == 0], w[g == 0])
  s1 <- sqrt(sum(w[g == 1] * (x[g == 1] - m1)^2) / sum(w[g == 1]))
  s0 <- sqrt(sum(w[g == 0] * (x[g == 0] - m0)^2) / sum(w[g == 0]))
  (m1 - m0) / sqrt((s1^2 + s0^2) / 2)
}
bal <- t(sapply(W, function(v) c(before = smd(d[[v]], d$A),
                                 after  = smd(d[[v]], d$A, d$w_a))))
round(bal, 3)

## ------------------------------- Box 5 --------------------------------
# Simulated data include the latent censoring time; with real data fit
# Surv(time, 1 - event) instead, because censoring is observed only when it occurs.
cens <- coxph(reformulate(W, response = "Surv(cens_time, cens_event)"), data = d)
bh   <- basehaz(cens, centered = FALSE)         # baseline cumulative hazard
lp_c <- predict(cens, type = "lp", reference = "zero")   # one value per patient
G <- function(t)                                # P(C > t | L): a vector of length n
  exp(-approx(bh$time, bh$hazard, xout = t, rule = 2)$y * exp(lp_c))
round(c(HR_dep = exp(coef(cens)[["dep"]]), HR_age = exp(coef(cens)[["age"]]),
        G3_min = min(G(3)), G3_mean = mean(G(3)), G3_max = max(G(3))), 3)

## ------------------------------- Box 6 --------------------------------
wkm <- function(a) {                            # weights change over time, so the
  idx <- which(d$A == a)                        # product-limit is computed by hand
  tt  <- sort(unique(d$time[idx][d$event[idx] == 1]))
  S <- 1; out_t <- 0; out_s <- 1
  for (t in tt) {
    w <- d$w_a[idx] / pmax(G(t)[idx], 0.05)     # treatment weight x censoring weight
    w[d$time[idx] < t] <- 0                     # only those still at risk count
    S <- S * (1 - sum(w[d$time[idx] == t & d$event[idx] == 1]) / sum(w))
    out_t <- c(out_t, t); out_s <- c(out_s, S)
  }
  list(time = out_t, surv = out_s)
}
iptw1 <- wkm(1); iptw0 <- wkm(0)
round(c(S0_3 = S_at(iptw0, 3), S1_3 = S_at(iptw1, 3),
        dRMST = rmst(iptw1) - rmst(iptw0)), 3)

## ------------------------------- Box 7 --------------------------------
cox_fit <- coxph(reformulate(c("A", W), response = "Surv(time, event)"), data = d)
bhf <- basehaz(cox_fit, centered = FALSE)
gf <- function(a, grid) {                       # standardize over the observed L
  H0 <- approx(bhf$time, bhf$hazard, xout = grid, rule = 2)$y
  nd <- d; nd$A <- a                            # everyone set to treatment a
  lp <- predict(cox_fit, newdata = nd, type = "lp", reference = "zero")
  vapply(H0, function(h) mean(exp(-exp(lp) * h)), numeric(1))
}
grid <- seq(0, tau, 0.05)
g1 <- list(time = grid, surv = c(1, gf(1, grid[-1])))
g0 <- list(time = grid, surv = c(1, gf(0, grid[-1])))
round(c(HR_A = exp(coef(cox_fit)[["A"]]), S0_3 = S_at(g0, 3), S1_3 = S_at(g1, 3),
        dRMST = rmst(g1) - rmst(g0)), 3)

## ------------------------------- Box 8 --------------------------------
K <- 10
edges <- seq(0, tau, length.out = K + 1)        # interval m ends at edges[m+1]
long <- do.call(rbind, lapply(seq_len(K), function(m) {
  r <- which(d$time > edges[m])                 # at risk at the start of interval m
  cbind(data.frame(id = r, m = m, A = d$A[r]), d[r, W],
        y_event = as.integer(d$event[r] == 1 & d$time[r] <= edges[m + 1]),
        y_cens  = as.integer(d$event[r] == 0 & d$time[r] <= edges[m + 1] &
                             d$time[r] < tau))
}))
c(rows = nrow(long), events = sum(long$y_event), censorings = sum(long$y_cens),
  empty_intervals = sum(tapply(long$y_event, long$m, sum) == 0))

## ------------------------------- Box 9 --------------------------------
haz <- glm(reformulate(c("A", W, "factor(m)"), response = "y_event"),
           family = binomial, data = long)
gform_dt <- function(a) {                       # chain the hazards, then average
  S <- rep(1, n); out <- numeric(K)
  for (m in seq_len(K)) {
    nd <- cbind(data.frame(A = a, m = m), d[, W])
    S <- S * (1 - predict(haz, newdata = nd, type = "response"))
    out[m] <- mean(S)                           # average over the observed L
  }
  list(time = c(0, edges[-1]), surv = c(1, out))
}
dt1 <- gform_dt(1); dt0 <- gform_dt(0)
round(c(S0_3 = S_at(dt0, 3), S1_3 = S_at(dt1, 3),
        dRMST = rmst_trap(dt1) - rmst_trap(dt0)), 3)

## ------------------------------- Box 10 -------------------------------
d$k_obs <- pmin(pmax(1L, findInterval(d$time, edges, rightmost.closed = TRUE)), K)
fW  <- paste(W, collapse = " + ")               # "age + sex + ... + screen"
fit_glm <- suppressWarnings(survtmle(
  ftime = d$k_obs, ftype = d$event, trt = d$A, adjustVars = d[, W],
  glm.trt = fW, glm.ftime = paste("trt +", fW, "+ t"),
  glm.ctime = paste("trt +", fW, "+ t"),
  method = "hazard", t0 = K, returnModels = TRUE))   # t0 = K keeps every model
round(c(S0_5 = 1 - fit_glm$est[[1, 1]], S1_5 = 1 - fit_glm$est[[2, 1]],
        SE_diff = sqrt(fit_glm$var[1, 1] + fit_glm$var[2, 2] -
                       2 * fit_glm$var[1, 2])), 3)

## ------------------------------- Box 11 -------------------------------
# survtmle returns one time point per call.  Its timepoints() helper re-uses the
# fitted nuisance models but mis-identifies them on R >= 4.2, so we hand them back
# to survtmle ourselves: the models are fitted once, only the targeting repeats.
tmle_curve <- function(fit, sl = FALSE) {
  nuis <- if (sl) list(SL.trt = fit$trtMod, SL.ftime = fit$ftimeMod,
                       SL.ctime = fit$ctimeMod)
          else    list(glm.trt = fit$trtMod, glm.ftime = fit$ftimeMod,
                       glm.ctime = fit$ctimeMod)
  S <- sapply(seq_len(K), function(t) 1 - suppressWarnings(do.call(survtmle, c(
    list(ftime = d$k_obs, ftype = d$event, trt = d$A, adjustVars = d[, W],
         method = "hazard", t0 = t), nuis)))$est[, 1])
  list(S0 = list(time = c(0, edges[-1]), surv = c(1, S[1, ])),   # row 1: A = 0
       S1 = list(time = c(0, edges[-1]), surv = c(1, S[2, ])))   # row 2: A = 1
}
cur <- tmle_curve(fit_glm); tmle0 <- cur$S0; tmle1 <- cur$S1
round(c(S0_3 = S_at(tmle0, 3), S1_3 = S_at(tmle1, 3),
        dRMST = rmst_trap(tmle1) - rmst_trap(tmle0)), 3)

## ------------------------------- Box 12 -------------------------------
# The same estimator with a data-adaptive initial fit: the treatment, censoring
# and event models are now Super Learner ensembles instead of main-terms glms.
SL.lib <- c("SL.mean", "SL.glm", "SL.earth")    # constant, linear, spline-based
set.seed(2026)
fit_sl <- suppressWarnings(survtmle(
  ftime = d$k_obs, ftype = d$event, trt = d$A, adjustVars = d[, W],
  SL.trt = SL.lib, SL.ftime = SL.lib, SL.ctime = SL.lib,
  method = "hazard", t0 = K, returnModels = TRUE))
cur_sl <- tmle_curve(fit_sl, sl = TRUE)
tmle_sl0 <- cur_sl$S0; tmle_sl1 <- cur_sl$S1
se_sl <- sqrt(fit_sl$var[1, 1] + fit_sl$var[2, 2] - 2 * fit_sl$var[1, 2])
round(rbind(treatment = fit_sl$trtMod$coef,                     # ensemble weights
            event     = fit_sl$ftimeMod[[1]]$coef,
            censoring = fit_sl$ctimeMod$coef), 3)
round(c(S0_3 = S_at(tmle_sl0, 3), S1_3 = S_at(tmle_sl1, 3),
        dRMST = rmst_trap(tmle_sl1) - rmst_trap(tmle_sl0), SE_S5 = se_sl), 3)

## ------------------------------- Box 13 -------------------------------
# Here the event of interest is death from cancer and death from another cause
# competes with it, more often in older and more comorbid patients.
set.seed(13)
d_cr <- d
other <- rexp(n, rate = 0.04 * exp(0.55 * ((d$age - 68) / 10) + 0.35 * d$comorb))
d_cr$status  <- with(d_cr, ifelse(other < time & other < tau, 2L, event))
d_cr$time_cr <- pmin(d_cr$time, other)
d_cr$status  <- factor(d_cr$status, 0:2,
                       c("censored", "cancer death", "other death"))
fit_aj <- survfit(Surv(time_cr, status) ~ A, data = d_cr)
cif <- summary(fit_aj, times = 3)$pstate
dimnames(cif) <- list(c("A = 0", "A = 1"),
                      c("alive", "cancer death", "other death"))
round(cif, 3)                                   # state probabilities at 3 years

## ------------------------------- Box 14 -------------------------------
set.seed(2026)
csf <- causal_survival_forest(X = as.matrix(d[, W]), Y = d$time,
                              W = d$A, D = d$event,
                              target = "RMST", horizon = tau)
cate <- predict(csf)$predictions                # one predicted benefit per patient
# the average effect, then the mean predicted benefit within each stage
round(c(average_treatment_effect(csf), tapply(cate, d$stage, mean)), 3)

## ------------------------------- Box 15 -------------------------------
rr_surv <- S_at(tmle_sl1, 3) / S_at(tmle_sl0, 3)   # survival ratio at t* = 3 years
rr_rmst <- rmst_trap(tmle_sl1) / rmst_trap(tmle_sl0)  # ratio of restricted means
evalue  <- function(rr) rr + sqrt(rr * (rr - 1))   # applies when rr >= 1
round(c(rr_surv = rr_surv, e_surv = evalue(rr_surv),
        rr_rmst = rr_rmst, e_rmst = evalue(rr_rmst)), 3)

## ------------------------------- Box 16 -------------------------------
# The data-generating process is known, so the truth needs no estimation:
# S(t) = exp(-lambda t^shape), and the restricted mean has a closed form.
S_true    <- function(lam, t) mean(exp(-lam * t^shape))
rmst_true <- function(lam) mean(lam^(-1 / shape) * gamma(1 + 1 / shape) *
                                 pgamma(lam * tau^shape, shape = 1 / shape))
pop <- sim_data(n = 4e5, seed = 99)             # population = a very large draw
true_rows <- rbind(
  "Truth (realized cohort)" = c(S_true(d$lam0, 3), S_true(d$lam1, 3),
                                rmst_true(d$lam1) - rmst_true(d$lam0)),
  "Truth (population)"      = c(S_true(pop$lam0, 3), S_true(pop$lam1, 3),
                                rmst_true(pop$lam1) - rmst_true(pop$lam0)))
curves <- list("Naive Kaplan-Meier"        = list(naive0, naive1),
               "IPTW + IPCW"               = list(iptw0, iptw1),
               "g-formula (Cox)"           = list(g0, g1),
               "g-formula (discrete time)" = list(dt0, dt1),
               "TMLE (survtmle)"           = list(tmle0, tmle1),
               "TMLE (survtmle + SL)"      = list(tmle_sl0, tmle_sl1))
discrete_curve <- c("g-formula (discrete time)", "TMLE (survtmle)",
                    "TMLE (survtmle + SL)")       # coarse K-grid: use trapezoid
table4 <- rbind(true_rows,
                t(sapply(names(curves), function(nm) {
                  x <- curves[[nm]]; f <- if (nm %in% discrete_curve) rmst_trap else rmst
                  c(S_at(x[[1]], 3), S_at(x[[2]], 3), f(x[[2]]) - f(x[[1]]))
                })))
colnames(table4) <- c("S0_3", "S1_3", "dRMST")
round(table4, 3)

## Box 12b (oracle TMLE) is fitted below; its row is appended to table4
## after it runs -- see the end of this script for the final table.

## ------------------------------- Box 12b -------------------------------
## Oracle: parametric TMLE whose working models include the exact functional
## forms used to generate the data (quadratic age, age:comorb interaction,
## stage:treatment interaction) -- an upper bound on what a correctly
## specified parametric model can achieve, for comparison with Box 11/12.
d_oracle <- d
d_oracle$agec       <- (d_oracle$age - 68) / 10
d_oracle$age2       <- d_oracle$agec^2
d_oracle$age_comorb <- d_oracle$agec * d_oracle$comorb
W_oracle  <- c(W, "age2", "age_comorb")
fW_oracle <- paste(W_oracle, collapse = " + ")
fit_oracle <- suppressWarnings(survtmle(
  ftime = d_oracle$k_obs, ftype = d_oracle$event, trt = d_oracle$A,
  adjustVars = d_oracle[, W_oracle],
  glm.trt   = fW_oracle,
  glm.ftime = paste("trt * stage +", fW_oracle, "+ t"),
  glm.ctime = paste("trt +", fW_oracle, "+ t"),
  method = "hazard", t0 = K, returnModels = TRUE))
tmle_curve_oracle <- function(fit) {                # adjustVars differ from tmle_curve
  nuis <- list(glm.trt = fit$trtMod, glm.ftime = fit$ftimeMod, glm.ctime = fit$ctimeMod)
  S <- sapply(seq_len(K), function(t) 1 - suppressWarnings(do.call(survtmle, c(
    list(ftime = d_oracle$k_obs, ftype = d_oracle$event, trt = d_oracle$A,
         adjustVars = d_oracle[, W_oracle], method = "hazard", t0 = t), nuis)))$est[, 1])
  list(S0 = list(time = c(0, edges[-1]), surv = c(1, S[1, ])),
       S1 = list(time = c(0, edges[-1]), surv = c(1, S[2, ])))
}
cur_oracle <- tmle_curve_oracle(fit_oracle)
oracle0 <- cur_oracle$S0; oracle1 <- cur_oracle$S1
round(c(S0_3 = S_at(oracle0, 3), S1_3 = S_at(oracle1, 3),
        dRMST = rmst_trap(oracle1) - rmst_trap(oracle0)), 3)

## Final Table 4, with the oracle row appended.
table4 <- rbind(table4, "TMLE (oracle, correct forms)" =
  c(S_at(oracle0, 3), S_at(oracle1, 3), rmst_trap(oracle1) - rmst_trap(oracle0)))
round(table4, 3)

## ------------------------------- Box 13 (competing risks) ----------------
## Here the event of interest is death from cancer and death from another
## cause competes with it, more often in older and more comorbid patients.
set.seed(13)
d_cr <- d
other <- rexp(n, rate = 0.04 * exp(0.55 * ((d$age - 68) / 10) + 0.35 * d$comorb))
d_cr$status  <- with(d_cr, ifelse(other < time & other < tau, 2L, event))
d_cr$time_cr <- pmin(d_cr$time, other)
d_cr$status  <- factor(d_cr$status, 0:2, c("censored", "cancer death", "other death"))
fit_aj <- survfit(Surv(time_cr, status) ~ A, data = d_cr)
cif_crude <- summary(fit_aj, times = 3)$pstate
dimnames(cif_crude) <- list(c("A = 0", "A = 1"), c("alive", "cancer death", "other death"))
round(cif_crude, 3)

## Horizon-IPCW x IPTW causal cumulative incidence at t* = 3 (fills the
## placeholder in main.tex Output 13).
t_star <- 3
known  <- d_cr$time_cr >= t_star | d_cr$status != "censored"
state  <- ifelse(d_cr$time_cr >= t_star, "alive", as.character(d_cr$status))
w_c    <- ifelse(known, 1 / pmax(G(pmin(d_cr$time_cr, t_star)), 0.05), 0)
w      <- d$w_a * w_c
states <- c("alive", "cancer death", "other death")
cif_causal <- t(sapply(0:1, function(a) {
  i <- d_cr$A == a
  sapply(states, function(s) sum(w[i] * (state[i] == s)) / sum(w[i]))
}))
dimnames(cif_causal) <- list(c("A = 0", "A = 1"), states)
round(cif_causal, 3)

## ------------------------------- Box 19a --------------------------------
## Bootstrap 95% CI for the RMST difference: survtmle + Super Learner has no
## analytic standard error for the RMST contrast (only for S(t0)), so the
## bootstrap refits the whole estimator -- including the Super Learner step
## -- in each resample. Parallel, as in Box 17.
boot_rmst <- function(b) {
  idx_b <- sample(seq_len(n), n, replace = TRUE)
  d_b <- d[idx_b, ]; rownames(d_b) <- NULL      # duplicate row names break survtmle
  fit_b <- suppressWarnings(survtmle(
    ftime = d_b$k_obs, ftype = d_b$event, trt = d_b$A, adjustVars = d_b[, W],
    SL.trt = SL.lib, SL.ftime = SL.lib, SL.ctime = SL.lib,
    method = "hazard", t0 = K, returnModels = TRUE))
  nuis <- list(SL.trt = fit_b$trtMod, SL.ftime = fit_b$ftimeMod, SL.ctime = fit_b$ctimeMod)
  S <- sapply(seq_len(K), function(t) 1 - suppressWarnings(do.call(survtmle, c(
    list(ftime = d_b$k_obs, ftype = d_b$event, trt = d_b$A, adjustVars = d_b[, W],
         method = "hazard", t0 = t), nuis)))$est[, 1])
  c0 <- list(time = c(0, edges[-1]), surv = c(1, S[1, ]))
  c1 <- list(time = c(0, edges[-1]), surv = c(1, S[2, ]))
  rmst_trap(c1) - rmst_trap(c0)
}
set.seed(1234); B <- 200
ncores <- max(1L, parallel::detectCores() - 1L)
t_start <- Sys.time()
dRMST_boot <- unlist(parallel::mclapply(seq_len(B), boot_rmst, mc.cores = ncores))
cat("Bootstrap elapsed:", round(difftime(Sys.time(), t_start, units = "mins"), 1),
    "minutes on", ncores, "cores\n")
c(lo = round(quantile(dRMST_boot, 0.025), 3),
  hi = round(quantile(dRMST_boot, 0.975), 3),
  diff = round(quantile(dRMST_boot, 0.5), 3))
