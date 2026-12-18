## =============================================================================
##  Causal inference for time-to-event outcomes -- tutorial code (Boxes 1-17 and 20)
##  Miguel Angel Luque-Fernandez, University of Granada
##
##  Run this file from top to bottom in one R session.  It reproduces every R
##  output box and Table 4 of the article.  Box 18 (the replication study
##  behind Table 5) is the script replicate_simulation.R, and Box 19 (the
##  figures) is figures.R; run them in that order afterwards.
##
##  WHO THIS FILE IS FOR
##  --------------------
##  These extended comments are aimed at a junior statistician or R programmer
##  who knows regression and survival analysis basics (Cox models,
##  Kaplan-Meier) but is new to the *causal inference* machinery: potential
##  outcomes, inverse-probability weighting, the g-formula, and targeted
##  maximum likelihood estimation (TMLE). Where a function call isn't
##  self-explanatory from its name, there is a comment saying what it
##  computes and why it is needed, not just what the syntax does.
##
##  THE BIG PICTURE
##  ----------------
##  We simulate a cohort where treatment assignment depends on prognosis
##  (older, sicker, more deprived patients are less likely to get optimal
##  treatment). A naive comparison of survival between treated and untreated
##  patients is therefore confounded: treated patients would have done better
##  even without treatment, so the crude difference overstates the true
##  benefit. The rest of the script walks through six different ways to
##  remove that confounding, each making a different modeling assumption,
##  and because this is a *simulation* we know the true treatment effect and
##  can check how close each estimator gets.
##
##  The style is deliberately plain: base R plus four packages, short
##  functions, one idea per block, and a comment on anything not self-evident.
## =============================================================================

## ------------------------------- Box 1 --------------------------------

## Load packages and simulate the cohort.
##   survival   -- Kaplan-Meier and Cox models (base survival analysis)
##   survtmle   -- targeted maximum likelihood estimation (TMLE) for discrete-
##                 time survival outcomes; this is the main causal-inference
##                 workhorse used from Box 10 onward
##   SuperLearner -- an ensemble ("stacking") learner; survtmle calls it
##                 internally when you ask for a data-adaptive (SL.*) fit
##   grf        -- generalized random forests; used in Box 14 for a causal
##                 survival forest (individual-level treatment effects)
suppressMessages({
  library(survival); library(survtmle); library(SuperLearner); library(grf)
})

tau   <- 5      # horizon of the analysis: we only ask "what happens by year 5"
shape <- 1.25   # Weibull shape of the event-time distribution (see sim_data below)
# The adjustment set: everything recorded at diagnosis. In causal-inference
# language this is "L", the set of covariates we assume is sufficient to
# remove confounding between treatment A and outcome T (no unmeasured
# confounding). This is an assumption, not something the data can verify.
W <- c("age", "sex", "dep", "stage", "comorb", "emerg", "screen")

## sim_data(): the data-generating process (DGP).
## Because we write the DGP ourselves, we know the *true* causal effect (it's
## built into lam0/lam1 below), which is normally unknowable with real data.
## That known truth is what lets every estimator in this script be graded.
##
## A colorectal cancer registry cohort with inequalities in access to treatment.
## A = guideline-concordant treatment (resection plus adjuvant chemotherapy).
sim_data <- function(n = 2000, seed = 2026) {
  set.seed(seed)                                             # reproducibility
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
  # lpA is the linear predictor for "receives optimal treatment", on the
  # log-odds scale. Older, sicker and more deprived patients are treated
  # less; age enters as a curve (agec^2) and interacts with comorbidity, so
  # a main-terms-only model that an analyst would fit is close to this truth
  # but not exactly right that is the gap is what Box 12's Super Learner and
  # Box 16's "oracle" model are designed to probe.
  lpA <- 1.10 - 0.60 * agec - 0.35 * agec^2 - 0.45 * comorb - 0.25 * depc -
         0.85 * emerg + 0.40 * screen - 0.25 * (stage - 2.5) - 0.30 * agec * comorb
  A <- rbinom(n, 1, plogis(lpA))                  # the observed treatment
  # Death: Weibull hazard; the benefit of treatment shrinks with stage
  # (bA becomes less negative as stage increases, i.e. less protective).
  # ba is the log-hazard ratio for treatment, which is negative because treatment
  # is protective. The rest of the linear predictor is the log-baseline hazard,
  # which depends on age, comorbidity, deprivation, emergency presentation,
  # and screening status. The log-baseline hazard is linear in agec, but the
  # true treatment effect is not linear in agec because of the interaction with
  # comorbidity.
  lrate <- log(0.085) + 0.55 * (stage - 1) + 0.35 * agec + 0.15 * agec^2 +
           0.30 * comorb + 0.12 * depc + 0.30 * emerg - 0.15 * screen
  bA   <- -(0.80 - 0.15 * (stage - 1))
  lam0 <- exp(lrate); lam1 <- exp(lrate + bA)   # rates if untreated and if treated
  # KEY TRICK for simulating potential outcomes: draw ONE uniform random
  # number U per patient, and use the SAME U to generate both T0 (the death
  # time this patient would have had if untreated) and T1 (if treated), via
  # the inverse-CDF (quantile) transform of the Weibull distribution. This
  # is what makes T0 and T1 *potential outcomes for the same patient* rather
  # than two unrelated random draws, the causal-inference definition of an
  # individual treatment effect is T0 vs T1 for one person, not a comparison
  # across different people.
  U  <- runif(n)                                # one draw: both potential outcomes
  T0 <- (-log(U) / lam0)^(1 / shape) # T0 is the death time this patient would have had if untreated assuming 
                                     # a Weibull distribution with shape parameter `shape` and rate parameter `lam0`. 
  T1 <- (-log(U) / lam1)^(1 / shape) # T1 is the death time this patient would have had if treated assuming 
                                     # a Weibull distribution with shape parameter `shape` and rate parameter `lam1`.
  Tobs <- ifelse(A == 1, T1, T0)     # because consistency, we only observe the potential outcome corresponding to the treatment actually received
  C <- rexp(n, rate = 0.07 * exp(0.20 * depc + 0.15 * agec))  # loss to follow-up is more likely for older and more deprived patients
  data.frame(age, sex, dep, stage, comorb, emerg, screen, A,
             time  = pmin(Tobs, C, tau),                   # observed follow-up time
             event = as.integer(Tobs <= C & Tobs <= tau),  # 1 = death observed
             cens_time  = pmin(C, Tobs, tau),              # censoring time (for the censoring model)
             cens_event = as.integer(C < pmin(Tobs, tau)), # 1 = censored before tau (for the censoring model)
             # cens_time and cens_event are needed to fit the censoring model in Box 5. 
             # They are included here for completeness and to illustrate how the censoring model is constructed.
             # The censoring model is fit to Surv(cens_time, cens_event) in Box 5, which treats "censoring" 
             # as the event of interest and "death" as the competing/censoring event for that model.
             lam0 = lam0, lam1 = lam1, T0 = T0, T1 = T1)   # kept for Box 17's truth 
             # These are the potential outcomes for censoring, which are not observed in practice, but are known in this simulation.
            
}
d <- sim_data() # simulate the cohort
n <- nrow(d)
table(treated = d$A,
      outcome = factor(d$event, 0:1, c("alive or censored", "death"))) # check the crude counts of treated vs untreated and alive vs dead

## ------------------------------- Box 2 --------------------------------

## HELPER FUNCTIONS reused by every estimator below, plus the naive (crude,
## confounded) comparison that the rest of the script tries to fix.

# Kaplan-Meier curve as a list
km <- function(time, event) {           
  f <- survfit(Surv(time, event) ~ 1)           # Needed to add the initial point (0, 1) to the curve for rmst() below, which
                                                # expects a step function starting at 1
  list(time = c(0, f$time), surv = c(1, f$surv))
}
# RMST(): the Restricted Mean Survival Time up to tau, i.e. the area under
# the survival curve from 0 to tau. Geometrically this is a step function
# (survival only changes at observed event times), so the exact area is a
# left-Riemann sum: for each interval between two consecutive time points,
# multiply its width by the survival probability that held throughout that
# interval (the value just BEFORE the drop, which is why we use `head(...)`
# on the survival vector, not `tail(...)`):
# area under a step curve up to tau

rmst <- function(x)                            
  sum(diff(c(x$time, tau)) * head(c(x$surv, tail(x$surv, 1)), -1))

# The discrete-time g-formula and both TMLE fits (Boxes 9, 11, 12) don't
# return a true step function: they report survival probability only at
# K = 10 pre-specified grid points (every six months), as an APPROXIMATION
# to an underlying continuous decline. Treating that approximation as if it
# were a real step function (i.e. using rmst() on it) assumes survival stays
# flat at the start-of-interval value for the whole six months, which
# systematically overstates the area (survival is actually falling
# throughout the interval, not just at its end). The trapezoid rule allows
# averaging the survival probability at the start and end of each interval
# instead of using only the start value and the standard fix for
# integrating a curve that is only observed at a finite set of points.
# It requires the curve's time grid to reach tau exactly (checked by
# stopifnot below), unlike rmst() above, which extends to tau explicitly by
# appending it to the time vector.
rmst_trap <- function(x) {
  stopifnot(isTRUE(all.equal(tail(x$time, 1), tau)))
  sum(diff(x$time) * (head(x$surv, -1) + tail(x$surv, -1)) / 2)
} # trapezoid rule for integrating a step function where -1 means "all but the last element" and +1 means "all but the first element"

# S_at(): read the survival probability off a curve at an arbitrary time t,
# using "constant" (step-function, carry-forward) interpolation. The
# correct interpolation for a survival curve, which only changes at event
# times and is flat in between.

S_at <- function(x, t) approx(x$time, x$surv, xout = t, method = "constant",
                              rule = 2)$y       # survival at a given time, where rule = 2 means:
                                                # "if t is outside the range of x$time, return the nearest endpoint value"

# The NAIVE estimator: just compare Kaplan-Meier curves by observed
# treatment group, with no adjustment at all. Because sicker/older/more
# deprived patients are both less likely to be treated AND more likely to
# die regardless of treatment, this comparison attributes some of their
# worse prognosis to "not being treated". That is confounding bias, and
# it is usually the single largest source of error in an observational
# comparison. Every other estimator in this script exists to remove it.

naive1 <- km(d$time[d$A == 1], d$event[d$A == 1])
naive0 <- km(d$time[d$A == 0], d$event[d$A == 0])
round(c(S0_3 = S_at(naive0, 3), S1_3 = S_at(naive1, 3),
        dRMST = rmst(naive1) - rmst(naive0)), 3)

## ------------------------------- Box 3 --------------------------------

## INVERSE PROBABILITY OF TREATMENT WEIGHTING (IPTW),
## step 1: the propensity score
## Instead of adjusting for confounders by putting them in the
## outcome model, IPTW re-weights the sample so that treated and untreated
## patients look alike on the confounders as if treatment had been
## assigned at random. The propensity score e(L) = P(A=1 | L) is the
## probability of being treated given the covariates; each patient is then
## weighted by the inverse of the probability of the treatment they actually
## received, which upweights patients whose treatment was "surprising" given
## their covariates (e.g. a sick, elderly patient who WAS treated) and
## downweights those whose treatment was "typical."

f_ps <- reformulate(W, response = "A")          # builds the formula A ~ age + sex + ... + screen
ps   <- glm(f_ps, family = binomial, data = d)  # logistic regression for the propensity score
d$ps <- fitted(ps)                              # fitted() extracts predicted P(A=1 | L) per patient
pA   <- mean(d$A)                               # marginal (unconditional) probability of treatment

# Stabilized weights: 
# Dividing by the propensity score alone (1/e(L)) gives
# "unstabilized" IPTW weights, which can have enormous variance when e(L) is
# close to 0 or 1. Multiplying the numerator by the marginal probability of
# treatment (pA) instead of 1 gives "stabilized" weights that have the same
# expectation (the weighted pseudo-population still represents everyone) but
# much less variance. It is the standard practical recommendation.

d$w_a <- ifelse(d$A == 1, pA / d$ps, (1 - pA) / (1 - d$ps))  # stabilized weights
d$w_a <- pmin(d$w_a, quantile(d$w_a, 0.99))     # truncate at the 99th percentile: a
                                                # small number of extreme weights can
                                                # otherwise dominate every downstream
                                                # weighted calculation
ess  <- function(w) sum(w)^2 / sum(w^2)         # effective sample size: how many
                                                # unweighted observations the weighted
                                                # sample is "worth" if it is much lower than n
                                                # signals a few patients carry most weight
# Reference for ess: Austin, P. C., & Stuart, E. A. (2015). Moving towards best practice when using inverse probability 
# of treatment weighting (IPTW) using the propensity score to estimate causal treatment effects 
# in observational studies. Statistics in Medicine, 34(28), 3661–3679. 

round(c(PS_min = min(d$ps), PS_max = max(d$ps), W_max = max(d$w_a),
        W_mean = mean(d$w_a), ESS = ess(d$w_a)), 2)

## ------------------------------- Box 4 --------------------------------

## Diagnostic: did the weighting actually work? 
## Compute the standardized mean difference (SMD) of each covariate between treatment groups, 
## before and after weighting. A common rule of thumb is that |SMD| < 0.1 after
## weighting indicates good balance; values still above that threshold mean
## the weights have not fully removed the imbalance on that covariate, and
## any causal conclusion drawn from the weighted comparison should be
## treated cautiously.

smd <- function(x, g, w = rep(1, length(x))) {  # standardized mean difference
  m1 <- weighted.mean(x[g == 1], w[g == 1])
  m0 <- weighted.mean(x[g == 0], w[g == 0])
  s1 <- sqrt(sum(w[g == 1] * (x[g == 1] - m1)^2) / sum(w[g == 1]))
  s0 <- sqrt(sum(w[g == 0] * (x[g == 0] - m0)^2) / sum(w[g == 0]))
  (m1 - m0) / sqrt((s1^2 + s0^2) / 2)            # difference in means, scaled by
                                                 # pooled standard deviation
}
bal <- t(sapply(W, function(v) c(before = smd(d[[v]], d$A), 
                                 after  = smd(d[[v]], d$A, d$w_a)))) 
round(bal, 3)
# Before w == 1 and after w == d$w_a. 
# So, the SMD is computed for each covariate in W, comparing the treated (A==1) and untreated (A==0) groups.
# Sapply: loops over each covariate name v in the vector W
# t: transpose 7x2 matrix to display the results

## ------------------------------- Box 5 --------------------------------

## IPTW step 2: inverse probability of CENSORING weighting (IPCW). Patients
## who are lost to follow-up before tau are, in effect, another source of
## selection bias if the reasons for dropping out are related to prognosis
## (here, deprivation and age). IPCW re-weights the still-at-risk patients
## at each time point by the inverse of their probability of remaining
## uncensored, so that those still being followed stand in for those who
## dropped out with similar covariates.

# Simulated data include the latent censoring time (we KNOW when someone
# would have been censored even if they died first, because we generated
# both i.e., time to the event and the censoring time: time and cens_time). 
# With real data you cannot observe this, so fit the censoring model
# to Surv(time, 1 - event) instead i.e., treat "censoring" as the event of
# interest and "death" as the competing/censoring event for THIS model.

cens <- coxph(reformulate(W, response = "Surv(cens_time, cens_event)"), data = d)
bh   <- basehaz(cens, centered = FALSE)          # the baseline cumulative hazard
                                                 # curve, needed to reconstruct
                                                 # each patient's survival curve
lp_c <- predict(cens, type = "lp", reference = "zero")   # linear predictor (log
                                                 # hazard ratio) for censoring, one
                                                 # value per patient and reference zero (the baseline hazard is the hazard for a patient with all covariates at their reference level, i.e. zero on the linear predictor scale)
                                                 
# G: P(C > t | L): the probability of NOT having been censored by time t,
                                                 # for each patient. G is a vector of
G <- function(t)                                 # length n, reused by Boxes 6 and 13
  exp(-approx(bh$time, bh$hazard, xout = t, rule = 2)$y * exp(lp_c)) # Accumulated hazard at time t (from the baseline cumulative hazard) multiplied by the patient's relative hazard (exp(lp_c)) gives the patient's cumulative hazard at time t. The survival probability is then exp(-cumulative hazard).
  round(c(HR_dep = exp(coef(cens)[["dep"]]), HR_age = exp(coef(cens)[["age"]]),
        G3_min = min(G(3)), G3_mean = mean(G(3)), G3_max = max(G(3))), 3)

## ------------------------------- Box 6 --------------------------------
  
## The weighted Kaplan-Meier curve (IPTW+IPCW): combine the treatment weight (Box 3) and
## the time-varying censoring weight (Box 5) into the full IPTW+IPCW
## estimator. Because the censoring weight changes at every event time (it
## depends on G(t), evaluated at the CURRENT time t inside the loop), this
## cannot be computed with a single call to survfit() with fixed weights.
## The product-limit (Kaplan-Meier) formula has to be written out by hand,
## recomputing who is "at risk" and what they are worth at each event time.
  
wkm <- function(a) {                            # weights change over time, so the
  idx <- which(d$A == a)                        # product-limit is computed by hand
  tt  <- sort(unique(d$time[idx][d$event[idx] == 1]))   # distinct event times in arm a
  S <- 1; out_t <- 0; out_s <- 1
  for (t in tt) {
    w <- d$w_a[idx] / pmax(G(t)[idx], 0.05)     # treatment weight x censoring weight;
                                                # G is bounded away from 0 so that a
                                                # patient with near-certain censoring
                                                # does not get an enormous weight
    w[d$time[idx] < t] <- 0                     # only those still at risk at time t count
    S <- S * (1 - sum(w[d$time[idx] == t & d$event[idx] == 1]) / sum(w))
    out_t <- c(out_t, t); out_s <- c(out_s, S)
  }
  list(time = out_t, surv = out_s)
}
iptw1 <- wkm(1); iptw0 <- wkm(0)
round(c(S0_3 = S_at(iptw0, 3), S1_3 = S_at(iptw1, 3),
        dRMST = rmst(iptw1) - rmst(iptw0)), 3)

## ------------------------------- Box 7 --------------------------------

## THE G-FORMULA (continuous time, Cox version). A completely different
## strategy from weighting: instead of re-weighting the observed sample,
## model the OUTCOME directly (here, with a Cox proportional-hazards model
## that includes treatment and all confounders), then ask the model what
## EVERY patient's survival curve would have been under treatment, and
## separately, under no treatment -- regardless of what they actually
## received. Averaging those predicted curves over the whole sample gives
## the standardized ("g-formula") counterfactual survival curve for each
## arm. This is sometimes called a generalization of "standardization" or "direct
## standardization" in epidemiology.

cox_fit <- coxph(reformulate(c("A", W), response = "Surv(time, event)"), data = d)
bhf <- basehaz(cox_fit, centered = FALSE)
gf <- function(a, grid) {                        # standardize over the observed L
  H0 <- approx(bhf$time, bhf$hazard, xout = grid, rule = 2)$y   # baseline cumulative
                                                 # hazard at each grid point
  nd <- d; nd$A <- a                             # a COPY of the data with everyone's
                                                 # treatment set to a (the counterfactual
                                                 # intervention) and covariates unchanged
  lp <- predict(cox_fit, newdata = nd, type = "lp", reference = "zero")
  vapply(H0, function(h) mean(exp(-exp(lp) * h)), numeric(1))   # average each patient's
                                                 # predicted survival at that grid point
}
grid <- seq(0, tau, 0.05)                        # a fine grid (0.05-year steps): with this
                                                 # many points, a left-Riemann sum is an
                                                 # adequate approximation to the true
                                                 # continuous curve, so rmst() (not
                                                 # rmst_trap()) is appropriate here
g1 <- list(time = grid, surv = c(1, gf(1, grid[-1])))
g0 <- list(time = grid, surv = c(1, gf(0, grid[-1])))
round(c(HR_A = exp(coef(cox_fit)[["A"]]), S0_3 = S_at(g0, 3), S1_3 = S_at(g1, 3),
        dRMST = rmst(g1) - rmst(g0)), 3)

## ------------------------------- Box 8 --------------------------------

## Reshape the data into "person-interval" (long) format for the
## discrete-time models used from here on. Follow-up is split into K = 10
## six-month intervals; each patient contributes one row per interval they
## were alive and under observation at the START of, with an indicator of
## whether they died (y_event) or were censored (y_cens) DURING that
## interval. This is the standard data layout for discrete-time (pooled
## logistic) survival models, and is what both the discrete-time g-formula
## (Box 9) and survtmle (Boxes 10-12) expect.
K <- 10
edges <- seq(0, tau, length.out = K + 1)         # interval m spans (edges[m], edges[m+1]]
long <- do.call(rbind, lapply(seq_len(K), function(m) {
  r <- which(d$time > edges[m])                  # patients still at risk at the START
                                                 # of interval m (i.e. who hadn't already
                                                 # died or been censored by its start)
  cbind(data.frame(id = r, m = m, A = d$A[r]), d[r, W],
        y_event = as.integer(d$event[r] == 1 & d$time[r] <= edges[m + 1]),
        y_cens  = as.integer(d$event[r] == 0 & d$time[r] <= edges[m + 1] &
                             d$time[r] < tau))
}))
c(rows = nrow(long), events = sum(long$y_event), censorings = sum(long$y_cens),
  empty_intervals = sum(tapply(long$y_event, long$m, sum) == 0))
# minimum events and censorings in any one interval, cited in Section 6.5 of the
# manuscript -- a sanity check that no interval is so sparse that its
# hazard estimate is unstable.
c(min_events = min(tapply(long$y_event, long$m, sum)),
  min_censored = min(tapply(long$y_cens, long$m, sum)))

## ------------------------------- Box 9 --------------------------------

## THE G-FORMULA (discrete time). 
## The same standardization idea as Box 7,
## but now the outcome model is a single pooled logistic regression of the
## per-interval event indicator on treatment, covariates, AND a flexible
## function of the interval index (factor(m) -- a separate intercept per
## interval, which is the discrete-time analogue of a baseline hazard).
## Given fitted interval-specific hazards, the survival curve for arm a is
## built by CHAINING them together: S(m) = product of (1 - hazard) over all
## intervals up to and including m -- the discrete-time equivalent of the
## product-limit (Kaplan-Meier) formula.
haz <- glm(reformulate(c("A", W, "factor(m)"), response = "y_event"),
           family = binomial, data = long)
gform_dt <- function(a) {                       # chain the hazards, then average
  S <- rep(1, n); out <- numeric(K)
  for (m in seq_len(K)) {
    nd <- cbind(data.frame(A = a, m = m), d[, W])   # everyone, counterfactually
                                                 # assigned to arm a, in interval m
    S <- S * (1 - predict(haz, newdata = nd, type = "response"))
    out[m] <- mean(S)                           # average the per-patient survival
                                                 # probability over the observed L
  }
  list(time = c(0, edges[-1]), surv = c(1, out))
}
dt1 <- gform_dt(1); dt0 <- gform_dt(0)
# rmst_trap() (not rmst()): this curve lives on the coarse K = 10 grid, so use
# the trapezoid rule.
round(c(S0_3 = S_at(dt0, 3), S1_3 = S_at(dt1, 3), dRMST = rmst_trap(dt1) - rmst_trap(dt0)), 3)

## ------------------------------- Box 10 -------------------------------

## TARGETED MAXIMUM LIKELIHOOD ESTIMATION (TMLE), 
## step 1: a single time point
## TMLE is "doubly robust": it combines an outcome model (like the
## g-formula) WITH a treatment/censoring model (like IPTW), and gets the
## right answer if EITHER is correctly specified, not only if both are. It
## does this by fitting an initial outcome model, then adding a small
## "targeting" correction step driven by the treatment/censoring models,
## which is what makes the final estimate doubly robust and also delivers a
## valid standard error "for free" (the var element below) via the
## efficient influence function something the g-formula and IPTW
## estimators above do not provide without extra work (e.g. the bootstrap).
##
## k_obs discretizes each patient's observed time into the interval index
## (1..K) survtmle expects, instead of the continuous follow-up time.

d$k_obs <- pmin(pmax(1L, findInterval(d$time, edges, left.open = TRUE)), K)
fW  <- paste(W, collapse = " + ")               # "age + sex + ... + screen", built once
                                                 # and reused in every glm.* formula below
fit_glm <- suppressWarnings(survtmle(
  ftime = d$k_obs, ftype = d$event, trt = d$A, adjustVars = d[, W],
  glm.trt = fW, glm.ftime = paste("trt +", fW, "+ t"),
  glm.ctime = paste("trt +", fW, "+ t"),
  method = "hazard", t0 = K, returnModels = TRUE))   # t0 = K: target survival at the
                                                 # LAST interval (year 5); returnModels
                                                 # keeps the fitted treatment/event/
                                                 # censoring models so Box 11 can re-use
                                                 # them instead of refitting from scratch
round(c(S0_5 = 1 - fit_glm$est[[1, 1]], S1_5 = 1 - fit_glm$est[[2, 1]],
        SE_diff = sqrt(fit_glm$var[1, 1] + fit_glm$var[2, 2] -
                       2 * fit_glm$var[1, 2])), 3)   # Var(A - B) = Var(A) + Var(B) -
                                                 # 2*Cov(A,B): the standard formula for the
                                                 # variance of a difference of two
                                                 # (correlated) estimates

## ------------------------------- Box 11 -------------------------------

## TMLE step 2
## build the whole survival curve, not just one time point.
## survtmle returns one time point per call. Its own timepoints() helper is
## meant for exactly this (re-using the fitted nuisance models instead of
## refitting them at every interval), but it mis-identifies a fitted glm's
## class on R >= 4.2, so tmle_curve() below hands the already-fitted models
## back to survtmle itself at each interval -- doing the same computation
## timepoints() would, without relying on the broken helper.
##
## tmle_curve() is written to be reusable: Box 12 calls it with sl = TRUE
## for the Super Learner version, and Box 16 calls it with a different
## `data`/`adjust_vars` for the oracle model, rather than copy-pasting a
## near-identical function for each variant.

tmle_curve <- function(fit, sl = FALSE, data = d, adjust_vars = d[, W]) {
  nuis <- if (sl) list(SL.trt = fit$trtMod, SL.ftime = fit$ftimeMod,
                       SL.ctime = fit$ctimeMod)
          else    list(glm.trt = fit$trtMod, glm.ftime = fit$ftimeMod,
                       glm.ctime = fit$ctimeMod)
  S <- sapply(seq_len(K), function(t) 1 - suppressWarnings(do.call(survtmle, c(
    list(ftime = data$k_obs, ftype = data$event, trt = data$A,
         adjustVars = adjust_vars, method = "hazard", t0 = t), nuis)))$est[, 1])
  list(S0 = list(time = c(0, edges[-1]), surv = c(1, S[1, ])),   # row 1: A = 0
       S1 = list(time = c(0, edges[-1]), surv = c(1, S[2, ])))   # row 2: A = 1
}
cur <- tmle_curve(fit_glm); tmle0 <- cur$S0; tmle1 <- cur$S1
round(c(S0_3 = S_at(tmle0, 3), S1_3 = S_at(tmle1, 3),
        dRMST = rmst_trap(tmle1) - rmst_trap(tmle0)), 3)

## ------------------------------- Box 12 -------------------------------

## TMLE step 3 (using Super Learner for the nuisance models). The previous TMLE fit used: 
## replace the parametric (main-terms glm) nuisance models with
## a SUPER LEARNER ensemble -- a weighted combination of several candidate
## algorithms (here: the sample mean, a main-terms logistic regression, and
## a flexible spline-based model via the earth package), with weights chosen
## by cross-validation to minimize prediction error. The motivation: we saw
## in Box 1 that the TRUE treatment/outcome models are not simple main-terms
## functions of age (there's a quadratic term and an interaction), so a
## library that includes more flexible learners has a chance to pick that
## up, where the glm-only fit in Boxes 10-11 cannot.

SL.lib <- c("SL.mean", "SL.glm", "SL.earth")    # constant, linear, spline-based
set.seed(2026)                                  # SuperLearner's internal cross-
                                                 # validation folds are randomly drawn
fit_sl <- suppressWarnings(survtmle(
  ftime = d$k_obs, ftype = d$event, trt = d$A, adjustVars = d[, W],
  SL.trt = SL.lib, SL.ftime = SL.lib, SL.ctime = SL.lib,
  method = "hazard", t0 = K, returnModels = TRUE))
cur_sl <- tmle_curve(fit_sl, sl = TRUE)
tmle_sl0 <- cur_sl$S0; tmle_sl1 <- cur_sl$S1
se_sl <- sqrt(fit_sl$var[1, 1] + fit_sl$var[2, 2] - 2 * fit_sl$var[1, 2])
round(rbind(treatment = fit_sl$trtMod$coef,                     # ensemble weights:
            event     = fit_sl$ftimeMod[[1]]$coef,               # how much each
            censoring = fit_sl$ctimeMod$coef), 3)                # candidate learner
                                                 # contributes to the final fit -- weight
                                                 # concentrated on SL.earth (the flexible
                                                 # learner) signals the simpler models
                                                 # were inadequate for that nuisance piece
round(c(S0_3 = S_at(tmle_sl0, 3), S1_3 = S_at(tmle_sl1, 3),
        dRMST = rmst_trap(tmle_sl1) - rmst_trap(tmle_sl0), SE_S5 = se_sl), 3)

## ------------------------------- Box 13 -------------------------------

## COMPETING RISKS. Switch the outcome to death FROM CANCER specifically,
## with death from another cause as a competing event: a patient who dies
## of something else can no longer go on to die of cancer, so the two
## outcomes "compete" for the same patient. The Aalen-Johansen estimator
## (the multi-state generalization of Kaplan-Meier) gives the CUMULATIVE
## INCIDENCE of each outcome -- the actual probability of experiencing it by
## time t, properly accounting for the other outcome being possible too --
## which is the quantity you usually want for patient-facing absolute risk,
## as opposed to a cause-specific hazard, which answers a different
## (etiological) question. This box shows the CRUDE cumulative incidence
## first, then its confounding-adjusted (causal) counterpart.

set.seed(13)
d_cr <- d
other <- rexp(n, rate = 0.04 * exp(0.55 * ((d$age - 68) / 10) + 0.35 * d$comorb))
d_cr$status  <- with(d_cr, ifelse(other < time & other < tau, 2L, event))
d_cr$time_cr <- pmin(d_cr$time, other)
d_cr$status  <- factor(d_cr$status, 0:2,
                       c("censored", "cancer death", "other death"))
# Crude Aalen-Johansen (no adjustment): just as confounded as the naive
# Kaplan-Meier of Box 2, because it compares observed treatment groups.
fit_aj <- survfit(Surv(time_cr, status) ~ A, data = d_cr)   # survfit() detects the
                                                 # multi-state structure from the factor
cif_crude <- summary(fit_aj, times = 3)$pstate  # pstate = probability of being in each
                                                 # state (alive / cancer death / other) at t
dimnames(cif_crude) <- list(c("A = 0", "A = 1"),
                            c("alive", "cancer death", "other death"))
cat("Crude Aalen-Johansen at 3 years:\n")
round(cif_crude, 3)

# Causal (weighted) cumulative incidence at t* = 3: the SAME two weights
# built earlier (IPTW from Box 3, IPCW from Box 5, here evaluated at the
# single fixed horizon t* rather than varying over time), applied by Hajek
# standardization -- ask what state each patient is in at t* and take a
# weighted average of that one snapshot. Only patients whose state at t* is
# known (event, or still followed at/after t*) contribute; those censored
# before t* get weight 0, since their state at t* is unobserved.

t_star <- 3
known  <- d_cr$time_cr >= t_star | d_cr$status != "censored"
state  <- ifelse(d_cr$time_cr >= t_star, "alive", as.character(d_cr$status))
w_c    <- ifelse(known, 1 / pmax(G(pmin(d_cr$time_cr, t_star)), 0.05), 0)
w      <- d_cr$w_a * w_c                        # treatment weight x horizon-IPCW weight
states <- c("alive", "cancer death", "other death")
cif_causal <- t(sapply(0:1, function(a) {
  i <- d_cr$A == a
  sapply(states, function(s) sum(w[i] * (state[i] == s)) / sum(w[i]))
}))
dimnames(cif_causal) <- list(c("A = 0", "A = 1"), states)
cat("\nCausal (weighted) cumulative incidence at 3 years, horizon IPCW:\n")
round(cif_causal, 3)

## ------------------------------- Box 14 -------------------------------

## EFFECT HETEROGENEITY: a causal survival forest estimates each patient's
## INDIVIDUAL predicted treatment benefit (not just the average across the
## sample), using an honest-splitting random forest with a doubly robust
## estimating equation under the hood. This is useful for understanding
## WHO benefits most from treatment, here summarized by averaging the
## patient-level predictions within each disease stage.

set.seed(2026)
csf <- causal_survival_forest(X = as.matrix(d[, W]), Y = d$time,
                              W = d$A, D = d$event,
                              target = "RMST", horizon = tau)   # target = "RMST": the
                                                 # forest predicts each patient's
                                                 # individual RMST difference, not a
                                                 # hazard ratio or survival difference
cate <- predict(csf)$predictions                # one predicted benefit per patient
                                                 # (Conditional Average Treatment Effect)
# the average effect, then the mean predicted benefit within each stage
round(c(average_treatment_effect(csf), tapply(cate, d$stage, mean)), 3)

## ------------------------------- Box 15 -------------------------------

## SENSITIVITY ANALYSIS:
## the E-value. Every estimator above assumes "no
## unmeasured confounding" -- that W really does capture everything that
## affects both treatment and survival. That assumption cannot be tested
## from the data, but its CONSEQUENCES can be quantified: the E-value is the
## minimum strength of association (on the risk-ratio scale) that an
## unmeasured confounder would need to have with BOTH treatment and outcome
## to fully explain away the observed effect. A large E-value means a very
## strong, implausible confounder would be needed; a small one means a
## fairly weak, plausible confounder could overturn the result.

rr_surv <- S_at(tmle_sl1, 3) / S_at(tmle_sl0, 3)   # survival ratio at t* = 3 years,
                                                 # using the Super Learner TMLE curves
                                                 # from Box 12 as the best available estimate
rr_rmst <- rmst_trap(tmle_sl1) / rmst_trap(tmle_sl0)  # ratio of restricted means
evalue  <- function(rr) rr + sqrt(rr * (rr - 1))   # the E-value formula; applies when rr >= 1
                                                 # (for rr < 1, apply it to 1/rr instead)
round(c(rr_surv = rr_surv, e_surv = evalue(rr_surv),
        rr_rmst = rr_rmst, e_rmst = evalue(rr_rmst)), 3)

## ------------------------------- Box 16 -------------------------------

## THE ORACLE MODEL. Boxes 9-12 all use "main terms" models (age, sex, ...
## entered linearly), but Box 1 built in a quadratic age term and an
## age-by-comorbidity interaction that a main-terms model cannot capture.
## This box asks: if we GIVE the model those exact extra terms (quadratic
## age, age:comorbidity, and a stage:treatment interaction, matching how
## treatment's benefit was generated to shrink with stage), how much of the
## bias seen in Box 9-11 goes away? This is an "oracle" in the sense that a
## real analyst wouldn't know the true functional form in advance -- it is
## an upper bound on what a correctly specified PARAMETRIC model can
## achieve, for comparison with the data-ADAPTIVE Super Learner of Box 12.
## If Box 12 (Super Learner) and this oracle land close together, that is
## direct evidence the Super Learner successfully discovered the right
## functional form on its own. Its row is added to Table 4 in Box 17 below.

d_oracle <- d
d_oracle$agec       <- (d_oracle$age - 68) / 10
d_oracle$age2       <- d_oracle$agec^2                    # the quadratic term Box 1 used
d_oracle$age_comorb <- d_oracle$agec * d_oracle$comorb    # the interaction Box 1 used
W_oracle  <- c(W, "age2", "age_comorb")
fW_oracle <- paste(W_oracle, collapse = " + ")
fit_oracle <- suppressWarnings(survtmle(
  ftime = d_oracle$k_obs, ftype = d_oracle$event, trt = d_oracle$A,
  adjustVars = d_oracle[, W_oracle],
  glm.trt   = fW_oracle,
  glm.ftime = paste("trt * stage +", fW_oracle, "+ t"),  # trt * stage: a treatment-by-
                                                 # stage interaction, because Box 1's
                                                 # true model has the treatment effect
                                                 # shrink with stage
  glm.ctime = paste("trt +", fW_oracle, "+ t"),
  method = "hazard", t0 = K, returnModels = TRUE))
# Re-use tmle_curve() from Box 11 (with the oracle's own data/adjustment set)
# instead of writing a near-identical second copy of the targeting loop.
cur_oracle <- tmle_curve(fit_oracle, data = d_oracle, adjust_vars = d_oracle[, W_oracle])
oracle0 <- cur_oracle$S0; oracle1 <- cur_oracle$S1
round(c(S0_3 = S_at(oracle0, 3), S1_3 = S_at(oracle1, 3),
        dRMST = rmst_trap(oracle1) - rmst_trap(oracle0)), 3)

## ------------------------------- Box 17 -------------------------------

## THE TRUTH, and Table 4. Because the data-generating process is known
## (Box 1), the true survival curve and the true RMST have CLOSED-FORM
## expressions (no simulation or estimation needed): for a Weibull hazard,
## S(t) = exp(-lambda * t^shape), and its integral up to tau is an
## incomplete-gamma-function expression. This is what makes it possible to
## say, precisely, how biased each estimator above is -- something that
## is never directly knowable with real data.

S_true    <- function(lam, t) mean(exp(-lam * t^shape))
rmst_true <- function(lam) mean(lam^(-1 / shape) * gamma(1 + 1 / shape) *
                                 pgamma(lam * tau^shape, shape = 1 / shape))
pop <- sim_data(n = 4e5, seed = 99)             # population = a very large draw, so its
                                                 # truth is essentially the "population
                                                 # value" with negligible Monte Carlo error,
                                                 # as opposed to "Truth (realized cohort)"
                                                 # below, computed in the n = 2000 sample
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
stopifnot(all(discrete_curve %in% names(curves)))  # fail loudly, rather than silently
                                                 # falling back to the wrong integration
                                                 # rule, if a method above gets renamed
table4 <- rbind(true_rows,
                t(sapply(names(curves), function(nm) {
                  x <- curves[[nm]]; f <- if (nm %in% discrete_curve) rmst_trap else rmst
                  c(S_at(x[[1]], 3), S_at(x[[2]], 3), f(x[[2]]) - f(x[[1]]))
                })))
colnames(table4) <- c("S0_3", "S1_3", "dRMST")
# Append the oracle row fitted in Box 16, then print the full Table 4.
table4 <- rbind(table4, "TMLE (oracle, correct forms)" =
  c(S_at(oracle0, 3), S_at(oracle1, 3), rmst_trap(oracle1) - rmst_trap(oracle0)))
round(table4, 3)

## ------------------------------- Box 20 --------------------------------

## BOOTSTRAP CONFIDENCE INTERVAL for the RMST difference. 
## survtmle gives a standard error for the survival probability at one fixed time point
## (Box 10's SE_diff), but not for the RMST contrast directly, and deriving
## that analytically is involved (it requires the influence function of a
## WEIGHTED SUM of survival probabilities, not just one). The bootstrap
## sidesteps that: resample patients with replacement, refit the ENTIRE
## estimator (including the Super Learner step, so the resulting interval
## correctly reflects uncertainty in which learner the ensemble favors, not
## just in the final survival curve) on each resample, and take the
## empirical 2.5th/97.5th percentiles of the resulting RMST differences as
## the 95% confidence interval. This is slow (200 refits of a Super
## Learner-based TMLE) but conceptually the simplest fully general approach.

boot_rmst <- function(b) {
  tryCatch({                                    # a degenerate resample -- e.g. too few
                                                 # events in one arm -- can make survtmle
                                                 # fail to converge; tryCatch turns that
                                                 # into a recorded NA instead of crashing
                                                 # the whole bootstrap
    idx_b <- sample(seq_len(n), n, replace = TRUE)   # resample WITH replacement: the
                                                 # defining feature of the bootstrap
    d_b <- d[idx_b, ]; rownames(d_b) <- NULL    # duplicate row names (patient i's row
                                                 # can appear multiple times after
                                                 # resampling) break survtmle's internal
                                                 # indexing, so reset them to 1..n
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
  }, error = function(e) NA_real_)            # a degenerate resample fails to converge
}
# Reproducibility across parallel ("forked") processes: by default,
# parallel::mclapply gives each forked worker an independent random stream,
# so re-running this script would NOT reproduce the same 200 bootstrap
# resamples unless RNGkind is explicitly set to "L'Ecuyer-CMRG" (a parallel-
# safe random number generator with provably independent streams per
# worker) and mc.set.seed = TRUE is passed, as below.
RNGkind("L'Ecuyer-CMRG"); set.seed(1234)        # reproducible across mclapply forks
B <- 200
ncores <- max(1L, parallel::detectCores() - 1L) # leave one core free for the OS/other work
dRMST_boot <- unlist(parallel::mclapply(seq_len(B), boot_rmst, mc.cores = ncores,
                                         mc.set.seed = TRUE))
n_failed <- sum(is.na(dRMST_boot)); dRMST_boot <- dRMST_boot[!is.na(dRMST_boot)]
c(lo = round(quantile(dRMST_boot, 0.025), 3),   # the 2.5th and 97.5th percentiles of the
  hi = round(quantile(dRMST_boot, 0.975), 3),   # bootstrap distribution form the
  diff = round(quantile(dRMST_boot, 0.5), 3))   # "percentile bootstrap" 95% CI; the
                                                 # median across resamples is reported as
                                                 # the point estimate
