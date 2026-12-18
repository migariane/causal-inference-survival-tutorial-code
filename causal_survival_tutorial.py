"""
=============================================================================
 Causal inference for time-to-event outcomes -- Python appendix (Boxes B.1-B.7)
 Miguel Angel Luque-Fernandez, University of Granada

 Run this file from top to bottom in one Python session.  It mirrors the R
 tutorial on the same data-generating process.  Python's random number
 generator is not R's, so the simulated cohort is not the same cohort and the
 numbers differ from the R boxes; the structure of the analysis is identical.

 WHO THIS FILE IS FOR
 --------------------
 These extended comments are for a junior statistician/programmer who knows
 regression and survival analysis (Cox models, Kaplan-Meier) but is new to
 TMLE (targeted maximum likelihood estimation) and the "clever covariate"
 machinery used to make an estimator doubly robust. See
 causal_survival_tutorial.R for the equivalent R code and for extended
 comments on the data-generating process (Box B.1 here mirrors Box 1 there).

 The style is deliberately plain: short functions, one idea per block, and a
 comment on anything that is not self-evident.
=============================================================================
"""

# ---- Box B.1: simulate the registry cohort ----
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy.special import expit, gamma, gammainc
from lifelines import CoxPHFitter
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import KFold

tau = 5.0       # horizon of the analysis: 5 years
shape = 1.25    # Weibull shape of the event-time distribution

# Baseline adjustment set: everything recorded at diagnosis. This is "L" in
# causal-inference notation -- the covariates we assume are sufficient to
# remove confounding between treatment A and outcome T (the "no unmeasured
# confounding" assumption, which the data alone can never verify).
W = ["age", "sex", "dep", "stage", "comorb", "emerg", "screen"]


def sim_data(n=2000, seed=2026):
    """A colorectal cancer registry cohort with inequalities in care.

    A = receipt of guideline-concordant treatment (resection plus adjuvant
    chemotherapy); the outcome is death from any cause within 5 years.

    Because we write this data-generating process ourselves, we know the
    TRUE causal effect (built into lam0 vs lam1 below) -- something that is
    never directly knowable with real data. That known truth is what makes
    it possible to grade every estimator later in this file by how close it
    gets, rather than just comparing estimators to each other.
    """
    rng = np.random.default_rng(seed)

    # --- Patient and tumour characteristics recorded at diagnosis ---------
    age = np.round(np.clip(rng.normal(68, 11, n), 40, 90))   # age at diagnosis
    agec = (age - 68) / 10                                   # per decade
    sex = rng.binomial(1, 0.54, n)                           # 1 = male
    dep = rng.choice([1, 2, 3, 4, 5], n, p=[.18, .19, .20, .21, .22])
    depc = dep - 3                                           # centred on Q3
    screen = rng.binomial(1, expit(-0.9 - 0.25 * depc - 0.30 * agec))
    stage = 1 + rng.binomial(
        3, expit(-0.35 + 0.18 * depc - 0.80 * screen + 0.10 * agec))
    comorb = rng.binomial(2, expit(-1.00 + 0.45 * agec + 0.18 * depc))
    emerg = rng.binomial(1, expit(-1.60 + 0.30 * depc + 0.45 * (stage - 2.5)
                                  + 0.25 * agec))

    # --- Treatment: older, sicker, more deprived patients are treated less -
    # Age enters as a curve and interacts with comorbidity, so the main-terms
    # logistic model an analyst would fit is close to, but not equal to, the
    # truth -- this is the functional-form gap that Box B.6's cross-fitted
    # gradient boosting is designed to recover, where Box B.5's main-terms
    # logistic model cannot.
    lpA = (1.10 - 0.60 * agec - 0.35 * agec ** 2 - 0.45 * comorb
           - 0.25 * depc - 0.85 * emerg + 0.40 * screen
           - 0.25 * (stage - 2.5) - 0.30 * agec * comorb)
    A = rng.binomial(1, expit(lpA))

    # --- Death: Weibull hazard; the benefit of treatment shrinks with stage
    lrate = (np.log(0.085) + 0.55 * (stage - 1) + 0.35 * agec
             + 0.15 * agec ** 2 + 0.30 * comorb + 0.12 * depc
             + 0.30 * emerg - 0.15 * screen)
    bA = -(0.80 - 0.15 * (stage - 1))   # effect of treatment on the log rate
    lam0 = np.exp(lrate)                # rate if untreated
    lam1 = np.exp(lrate + bA)           # rate if treated

    # KEY TRICK for simulating potential outcomes: draw ONE uniform random
    # number U per patient, and transform it through the inverse Weibull CDF
    # with BOTH rates (lam0 and lam1) to get T0 and T1 -- the death time this
    # same patient would have had if untreated, and if treated, respectively.
    # Using the same U for both is what makes T0/T1 genuine potential
    # outcomes for one patient (the causal-inference definition of an
    # individual treatment effect), rather than two independent random draws
    # that happen to belong to the same row.
    U = rng.uniform(size=n)
    T0 = (-np.log(U) / lam0) ** (1 / shape)
    T1 = (-np.log(U) / lam1) ** (1 / shape)
    Tobs = np.where(A == 1, T1, T0)     # we only ever OBSERVE one of T0/T1

    # Loss to follow-up.  numpy parameterises the exponential by its scale,
    # which is one over the rate used in the R code.
    C = rng.exponential(1 / (0.07 * np.exp(0.20 * depc + 0.15 * agec)))

    return pd.DataFrame({
        "age": age, "sex": sex, "dep": dep, "stage": stage,
        "comorb": comorb, "emerg": emerg, "screen": screen, "A": A,
        "time": np.minimum(np.minimum(Tobs, C), tau),     # observed follow-up
        "event": ((Tobs <= C) & (Tobs <= tau)).astype(int),   # 1 = death seen
        "cens_time": np.minimum(np.minimum(C, Tobs), tau),   # follow-up time for the censoring model (= time)
        "cens_event": (C < np.minimum(Tobs, tau)).astype(int),   # 1 = lost to follow-up before death and tau
        "lam0": lam0, "lam1": lam1,
    })


d = sim_data()
n = len(d)

outcome = pd.Categorical.from_codes(d["event"], ["alive or censored", "death"])
print(pd.crosstab(pd.Series(d["A"].values, name="treated"),
                  pd.Series(outcome, name="outcome")))


# Box B.2: Kaplan-Meier helpers and the naive comparison 
def km(time, event):
    """Kaplan-Meier curve computed by hand, returned as a dict of arrays.

    lifelines has its own KaplanMeierFitter, but writing the product-limit
    formula out explicitly here makes the later weighted version
    (weighted_km, Box B.3) a transparent, one-line modification of this one,
    rather than a jump to a different library's API.
    """
    event_times = np.unique(time[event == 1])
    surv = 1.0
    out_t, out_s = [0.0], [1.0]
    for t in event_times:
        at_risk = np.sum(time >= t)            # still alive and followed up
        deaths = np.sum((time == t) & (event == 1))
        surv = surv * (1 - deaths / at_risk)    # the product-limit update
        out_t.append(t)
        out_s.append(surv)
    return {"time": np.array(out_t), "surv": np.array(out_s)}


def rmst(curve):
    """Area under a step curve up to tau (restricted mean survival time).

    A survival curve only changes at observed event times, so the exact
    area under it is a sum of rectangles: for each interval between two
    consecutive time points, width times the survival probability that held
    for the WHOLE interval (the value just before the next drop -- hence
    `s[:-1]`, the LEFT-hand value of each step, not the right-hand one).
    """
    t = np.append(curve["time"], tau)
    s = np.append(curve["surv"], curve["surv"][-1])
    return float(np.sum(np.diff(t) * s[:-1]))   # left-hand value of each step


def rmst_trap(curve):
    """Trapezoid-rule area, for curves on a coarse grid approximating a
    continuous decline (the discrete-time g-formula and both TMLEs): a
    left-Riemann sum overstates the area under that approximation. Requires
    the curve to reach tau exactly, unlike rmst() above, which extends to
    tau explicitly -- so check that precondition here.

    Why two different integration rules? rmst() above is EXACT for a real
    step function (survival is constant between two actual event times, so
    the left-hand value times the width IS the exact area). The curves from
    Boxes B.4-B.6 are different: they only report survival at K = 10
    pre-specified grid points, as an APPROXIMATION to an underlying
    continuous decline that is actually falling throughout each interval,
    not held flat until the end of it. Treating that approximation as if it
    were a true step function overstates the area; averaging the survival
    probability at the start and end of each grid interval (the trapezoid
    rule) is the standard correction for integrating a curve you only know
    at a finite set of points.
    """
    t, s = curve["time"], curve["surv"]
    assert np.isclose(t[-1], tau), "curve must reach tau for rmst_trap()"
    return float(np.sum(np.diff(t) * (s[:-1] + s[1:]) / 2))


def s_at(curve, t):
    """Survival at a given time: the step curve is constant between jumps."""
    idx = np.searchsorted(curve["time"], t, side="right") - 1
    idx = np.clip(idx, 0, len(curve["surv"]) - 1)
    return float(curve["surv"][idx])


def show(values):
    """Print a few named numbers on one short line, rounded to 3 decimals."""
    print("  ".join("%s=%.3f" % (k, v) for k, v in values.items()))


# The NAIVE estimator: compare Kaplan-Meier curves by observed treatment
# group with NO adjustment at all. Because sicker/older/more deprived
# patients are both less likely to be treated and more likely to die
# regardless of treatment, this crude comparison attributes some of their
# worse prognosis to "not being treated" -- confounding bias, and usually
# the single largest source of error in an observational comparison. Every
# estimator below exists to remove it.
is1 = d["A"].values == 1
naive1 = km(d["time"].values[is1], d["event"].values[is1])
naive0 = km(d["time"].values[~is1], d["event"].values[~is1])
show({"S0_3": s_at(naive0, 3), "S1_3": s_at(naive1, 3),
      "dRMST": rmst(naive1) - rmst(naive0)})


# Box B.3: IPTW for confounding and IPCW for censoring 
# INVERSE PROBABILITY OF TREATMENT WEIGHTING (IPTW): instead of adjusting
# for confounders inside the outcome model, re-weight the sample so that
# treated and untreated patients look alike on the confounders -- as if
# treatment had been randomly assigned. The propensity score e(L) = P(A=1|L)
# is the probability of being treated given the covariates; each patient is
# then weighted by the inverse of the probability of the treatment they
# ACTUALLY received.
ps_fit = smf.glm("A ~ " + " + ".join(W), data=d,
                 family=sm.families.Binomial()).fit()
ps = ps_fit.predict(d).values                 # propensity score, one per patient
pA = d["A"].mean()                            # marginal chance of treatment
# Stabilized weights: using pA (not 1) in the numerator gives weights with
# the same expectation as unstabilized IPTW (1/e(L)) but much lower
# variance -- the standard practical recommendation, especially when some
# propensity scores are close to 0 or 1.
w_a = np.where(d["A"] == 1, pA / ps, (1 - pA) / (1 - ps))   # stabilized
w_a = np.minimum(w_a, np.quantile(w_a, 0.99))               # truncate at p99:
                                                 # a handful of extreme weights can
                                                 # otherwise dominate every downstream
                                                 # weighted calculation

# Censoring model.  The simulated data carry the latent censoring time; with
# real data fit the Cox model to (time, 1 - event) instead, because censoring
# is only observed when it actually happens.
cens_fit = CoxPHFitter().fit(d[W + ["cens_time", "cens_event"]],
                             duration_col="cens_time", event_col="cens_event")


def cens_surv(times):
    """G(t | L) = P(C > t | L): the probability of NOT having been censored
    by time t, for every patient. Returns one row per requested time, one
    column per patient -- reused by weighted_km() below at every event time."""
    return cens_fit.predict_survival_function(d[W], times=times).values


def weighted_km(a):
    """Product-limit curve in arm a, with weights that change over time.

    lifelines cannot take a different weight at every time point, so the
    IPTW+IPCW product-limit estimator is written out explicitly here --
    this is Box B.2's km() function, with the treatment and censoring
    weights (w_a, cens_surv) folded into the product-limit update, instead
    of a plain unweighted death count.
    """
    idx = np.where(d["A"].values == a)[0]
    time = d["time"].values[idx]
    event = d["event"].values[idx]
    event_times = np.unique(time[event == 1])
    g_mat = cens_surv(event_times)             # censoring survival at each time
    surv = 1.0
    out_t, out_s = [0.0], [1.0]
    for k, t in enumerate(event_times):
        # treatment weight x censoring weight; G is bounded away from zero
        # so a patient with near-certain censoring doesn't get an enormous
        # weight.
        w = w_a[idx] / np.maximum(g_mat[k, idx], 0.05)
        w = np.where(time < t, 0.0, w)         # only those at risk count
        surv = surv * (1 - np.sum(w[(time == t) & (event == 1)]) / np.sum(w))
        out_t.append(t)
        out_s.append(surv)
    return {"time": np.array(out_t), "surv": np.array(out_s)}


iptw1 = weighted_km(1)
iptw0 = weighted_km(0)
show({"S0_3": s_at(iptw0, 3), "S1_3": s_at(iptw1, 3),
      "dRMST": rmst(iptw1) - rmst(iptw0)})


# Box B.4: discrete-time g-formula on person-interval data 
# THE G-FORMULA (discrete time): a completely different strategy from
# weighting. Instead of re-weighting the observed sample, model the OUTCOME
# directly -- here, a pooled logistic regression of the per-interval event
# indicator on treatment, covariates, and a flexible function of the
# interval index -- then ask the model what EVERY patient's survival curve
# would have been under treatment, and separately under no treatment,
# regardless of what they actually received. Averaging those predicted
# curves over the whole sample gives the "standardized" counterfactual
# survival curve for each arm.
K = 10                                   # number of follow-up intervals
width = tau / K                          # each interval is half a year
edges = np.linspace(0, tau, K + 1)       # interval m is (edges[m-1], edges[m]]


def make_long(data):
    """One row per patient and per interval in which the patient is at risk.

    This "long" or "person-interval" layout is the standard data shape for
    discrete-time (pooled logistic) survival models: each patient
    contributes one row per interval they were alive and under observation
    at the START of, with y_event/y_cens flagging what happened to them
    DURING that interval.
    """
    blocks = []
    for m in range(1, K + 1):
        at_risk = data["time"].values > edges[m - 1]
        block = data.loc[at_risk, ["A"] + W].copy()
        block["m"] = m
        block["id"] = np.where(at_risk)[0]
        t = data["time"].values[at_risk]
        e = data["event"].values[at_risk]
        block["y_event"] = ((e == 1) & (t <= edges[m])).astype(int)
        # Censoring at the horizon tau is administrative, not a loss to
        # follow-up, so it is not counted as a censoring event.
        block["y_cens"] = ((e == 0) & (t <= edges[m]) & (t < tau)).astype(int)
        blocks.append(block)
    return pd.concat(blocks, ignore_index=True)


def make_grid(data):
    """Every patient in every interval: used only to predict hazards.

    Unlike make_long(), this does NOT restrict to patients still at risk --
    it is the full "what would every patient's hazard be in every interval"
    grid needed to build each patient's COUNTERFACTUAL survival curve below,
    which requires predictions beyond the interval where they actually left
    the risk set.
    """
    return pd.concat([data[W].assign(m=m) for m in range(1, K + 1)],
                     ignore_index=True)


long = make_long(d)
grid = make_grid(d)

# Pooled logistic hazard with one intercept per interval, C(m) -- the
# discrete-time analogue of a baseline hazard, letting the risk of death
# vary flexibly from one six-month interval to the next.
haz_fit = smf.glm("y_event ~ A + " + " + ".join(W) + " + C(m)",
                  data=long, family=sm.families.Binomial()).fit()


def gformula_curve(a):
    """Chain the predicted hazards, then average over the observed covariates.

    Given fitted interval-specific hazards, each patient's survival curve
    is built by CHAINING them together (cumprod of 1 - hazard across
    intervals) -- the discrete-time equivalent of the Kaplan-Meier
    product-limit formula -- then averaged across patients to get the
    standardized, population-level counterfactual curve for arm a.
    """
    pred = haz_fit.predict(grid.assign(A=a)).values.reshape(K, n).T
    surv = np.cumprod(1 - pred, axis=1)        # patient-specific survival
    return {"time": np.append(0.0, edges[1:]),
            "surv": np.append(1.0, surv.mean(axis=0))}


gf1 = gformula_curve(1)
gf0 = gformula_curve(0)
show({"S0_3": s_at(gf0, 3), "S1_3": s_at(gf1, 3),
      "dRMST": rmst_trap(gf1) - rmst_trap(gf0)})   # rmst_trap(): this curve lives
                                                 # on the coarse K = 10 grid, so use the
                                                 # trapezoid rule, not rmst()


# Box B.5: TMLE for the RMST, from first principles 
# TARGETED MAXIMUM LIKELIHOOD ESTIMATION (TMLE). TMLE is "doubly robust": it
# combines an outcome model (like the g-formula above) WITH treatment and
# censoring models (like IPTW), and gets the right answer if EITHER is
# correctly specified, not only if both are. It does this with a two-step
# recipe: (1) fit initial ("naive") models for the event hazard, censoring
# hazard, and propensity score, then (2) add a small, data-driven
# "targeting" correction to the hazard, driven by a "clever covariate" built
# from the treatment and censoring models. That correction is what makes
# the final estimate doubly robust and also yields a valid standard error
# "for free" via its associated EFFICIENT INFLUENCE FUNCTION (the `infl`
# below) -- something the g-formula and IPTW estimators above do not
# provide without extra work (e.g. the bootstrap, Box 20 in the R code).
#
# The three nuisance models are the event hazard, the censoring hazard and the
# propensity score.  They are returned as plain arrays so that the targeting
# step below does not care how they were fitted.

def nuisances_logistic(data, long_df, grid_df):
    """Main-terms logistic models for the three nuisance quantities."""
    fml = " + ".join(W)
    h_fit = smf.glm("y_event ~ A + " + fml + " + C(m)", data=long_df,
                    family=sm.families.Binomial()).fit()
    # Within an interval the event comes first, so the censoring hazard is
    # fitted among the person-intervals that were survived.
    surviving = long_df.loc[long_df["y_event"] == 0]
    c_fit = smf.glm("y_cens ~ A + " + fml + " + C(m)", data=surviving,
                    family=sm.families.Binomial()).fit()
    p_fit = smf.glm("A ~ " + fml, data=data,
                    family=sm.families.Binomial()).fit()
    out = {"ps": p_fit.predict(data).values}
    for a in (0, 1):
        ga = grid_df.assign(A=a)
        out[("haz", a)] = h_fit.predict(ga).values.reshape(K, n).T
        out[("cens", a)] = c_fit.predict(ga).values.reshape(K, n).T
    return out


def logit(p):
    """Log-odds, with the probability kept away from 0 and 1."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def tmle_rmst(data, nuis, tol=1e-4, max_steps=50):
    """TMLE of the RMST difference over [0, tau] on person-interval data.

    The target is RMST_a, the area under the survival curve for arm a, built
    from a weighted sum of survival probabilities across the K intervals
    (see rmst_trap() above for the exact weights -- a corrected, trapezoid-
    rule version of the simpler left-Riemann sum). Each interval's hazard is
    "fluctuated" (nudged) by a one-parameter logistic submodel whose
    CLEVER COVARIATE combines the inverse propensity score (how likely this
    patient was to get their observed treatment), the inverse probability of
    still being uncensored (how likely they were to still be under
    observation), and the restricted survival still to come (how much of the
    RMST target depends on this particular interval's hazard). Iterating
    this fluctuation until it stops changing anything (the `for _ in
    range(max_steps)` loop below) is what "targets" the initial, possibly
    misspecified outcome model toward the RMST estimand specifically.
    """
    time = data["time"].values
    event = data["event"].values
    A = data["A"].values

    at_risk = time[:, None] > edges[None, :K]                   # n x K
    died = (event[:, None] == 1) & (time[:, None] <= edges[None, 1:]) & at_risk
    died = died.astype(float)

    prob_a = {1: np.clip(nuis["ps"], 0.025, 0.975)}   # propensity, clipped away from
                                                 # 0/1 so the clever covariate below
                                                 # (which divides by this) stays finite
    prob_a[0] = 1 - prob_a[1]

    # Probability of being uncensored on entry to each interval.  Censoring in
    # interval j acts at its end, so entering interval m needs intervals
    # 1..m-1 to have been survived without censoring.
    g_cens = {}
    for a in (0, 1):
        through = np.cumprod(1 - np.clip(nuis[("cens", a)], 1e-6, 1 - 1e-6),
                             axis=1)
        g_cens[a] = np.maximum(
            np.hstack([np.ones((len(data), 1)), through[:, :K - 1]]), 0.05)

    haz = {a: np.clip(nuis[("haz", a)], 1e-6, 1 - 1e-6).copy() for a in (0, 1)}
    obs_a = {a: (A == a).astype(float)[:, None] for a in (0, 1)}

    clever = {}
    for _ in range(max_steps):
        surv = {a: np.cumprod(1 - haz[a], axis=1) for a in (0, 1)}
        for a in (0, 1):
            # Restricted survival still to come: width * sum_{j>=m} S_a(j),
            # for j up to K-1 only, because S_a(K) does not enter the
            # left-Riemann area. The trapezoid-corrected target also depends
            # on S_a(K) through every interval's hazard (S(K) is their
            # product), contributing an extra 0.5 * width * S_a(K) to each
            # interval's clever covariate -- without this term, the
            # fluctuation below solves the score equation for the
            # left-Riemann RMST, not for the trapezoid-corrected one actually
            # reported as dRMST, and ic_mean's "near zero" check would
            # confirm convergence for the wrong estimand.
            head = surv[a][:, :K - 1]
            tail = width * np.cumsum(head[:, ::-1], axis=1)[:, ::-1]
            remaining = np.hstack([tail, np.zeros((len(data), 1))])
            remaining = remaining + 0.5 * width * surv[a][:, -1:]
            clever[a] = -remaining / (surv[a] * prob_a[a][:, None] * g_cens[a])

        # One logistic fluctuation per arm.  The two covariates have disjoint
        # support (one is zero whenever the other is not, since obs_a[1] and
        # obs_a[0] partition the sample by observed treatment), so a single
        # two-column fit solves both arms' score equations at once, instead
        # of needing two separate GLM calls.
        rows = at_risk.ravel()
        x = np.column_stack([(obs_a[1] * clever[1]).ravel()[rows],
                             (obs_a[0] * clever[0]).ravel()[rows]])
        # offset: the CURRENT hazard estimate (on the logit scale) is held
        # fixed as a fixed term, and the GLM below estimates only the small
        # fluctuation epsilon on top of it -- this is what "targeting" means
        # mechanically: a tiny, one-parameter-per-arm nudge to an existing fit,
        # not a fresh model fit from scratch.
        offset = np.where(A[:, None] == 1, logit(haz[1]), logit(haz[0]))
        step = sm.GLM(died.ravel()[rows], x, family=sm.families.Binomial(),
                      offset=offset.ravel()[rows]).fit()
        eps = step.params
        haz[1] = expit(logit(haz[1]) + eps[0] * clever[1])
        haz[0] = expit(logit(haz[0]) + eps[1] * clever[0])
        if np.max(np.abs(eps)) < tol:            # converged: the fluctuation no
            break                                 # longer changes the hazard estimate

    surv = {a: np.cumprod(1 - haz[a], axis=1) for a in (0, 1)}
    psi, infl = {}, {}
    for a in (0, 1):
        # Patient-specific restricted mean, then the average over patients.
        # width * sum_j S(j) is a left-Riemann sum over the K-interval grid,
        # which overstates the area under the curve the grid approximates;
        # add the trapezoid correction 0.5 * width * (S(tau) - 1) per patient
        # (equivalent to replacing the left-Riemann sum with the trapezoid
        # rule). The clever covariate above already targets this corrected
        # quantity, so this and the influence curve below are consistent.
        per_patient = width * (1 + surv[a][:, :K - 1].sum(axis=1))
        per_patient = per_patient + 0.5 * width * (surv[a][:, -1] - 1)
        # mean(per_patient) is exactly rmst_trap() applied to the mean curve
        # (trapezoid integration is linear in S), so compute it the same way
        # the g-formula curve does, rather than re-deriving it by hand here.
        mean_curve = {"time": np.append(0.0, edges[1:]),
                      "surv": np.append(1.0, surv[a].mean(axis=0))}
        psi[a] = rmst_trap(mean_curve)           # the point estimate for arm a
        # infl: the (estimated) EFFICIENT INFLUENCE FUNCTION for psi[a] -- one
        # value per patient, whose sample variance (via ic.std below) gives a
        # valid standard error for the RMST difference WITHOUT needing a
        # bootstrap, which is the main statistical payoff of using TMLE
        # instead of the g-formula or IPTW on their own.
        residual = obs_a[a] * clever[a] * (died - haz[a]) * at_risk
        infl[a] = residual.sum(axis=1) + per_patient - psi[a]

    ic = infl[1] - infl[0]
    diff = psi[1] - psi[0]
    se = ic.std(ddof=1) / np.sqrt(len(data))     # SE of the mean, from the influence
                                                 # curve's empirical standard deviation
    return {"dRMST": diff, "se": se, "lo": diff - 1.96 * se,
            "hi": diff + 1.96 * se, "ic_mean": ic.mean(),   # should be ~0 at
                                                 # convergence: TMLE's targeting step
                                                 # is CONSTRUCTED to solve the estimating
                                                 # equation mean(influence curve) = 0, so
                                                 # a value far from zero flags that the
                                                 # fluctuation loop stopped too early
            # Survival at 3 years is the end of interval 6; it comes from the
            # curve targeted at the RMST, so it is a by-product, not a target.
            "S0_3": surv[0][:, 5].mean(), "S1_3": surv[1][:, 5].mean()}


tmle_glm = tmle_rmst(d, nuisances_logistic(d, long, grid))
show({"dRMST": tmle_glm["dRMST"], "SE": tmle_glm["se"]})
print("95%% CI = (%.3f, %.3f)" % (tmle_glm["lo"], tmle_glm["hi"]))
print("mean influence curve = %.2e" % tmle_glm["ic_mean"])


# Box B.6: the same TMLE with cross-fitted gradient boosting
def new_booster():
    """A small gradient boosting classifier, the same settings everywhere."""
    return HistGradientBoostingClassifier(
        max_iter=200, learning_rate=0.1, min_samples_leaf=40,
        random_state=2026)


def nuisances_boosting(data, long_df, grid_df, n_folds=5):
    """The same three nuisance models, cross-fitted over patients.

    Each patient's predictions come from models that never saw that patient,
    so the fit cannot be over-optimistic about them (a model can always fit
    its own training data better than new data, which would otherwise bias
    the TMLE targeting step). This is called CROSS-FITTING: split patients
    into n_folds groups, and for each group, fit the nuisance models on
    everyone ELSE, then predict for that held-out group. Folds are formed
    over PATIENTS, not over person-intervals, otherwise different rows
    belonging to the same patient could end up on both sides of the split,
    partially defeating the purpose.
    """
    feats = ["A"] + W + ["m"]
    out = {"ps": np.zeros(len(data)),
           ("haz", 0): np.zeros((len(data), K)),
           ("haz", 1): np.zeros((len(data), K)),
           ("cens", 0): np.zeros((len(data), K)),
           ("cens", 1): np.zeros((len(data), K))}

    # grid rows are stacked interval by interval; this recovers the patient.
    grid_id = np.tile(np.arange(len(data)), K)
    folds = KFold(n_splits=n_folds, shuffle=True, random_state=2026)

    for train_ids, test_ids in folds.split(np.arange(len(data))):
        in_train = long_df["id"].isin(train_ids).values
        train_rows = long_df.loc[in_train]
        surviving = train_rows.loc[train_rows["y_event"] == 0]

        haz_model = new_booster().fit(train_rows[feats], train_rows["y_event"])
        cens_model = new_booster().fit(surviving[feats], surviving["y_cens"])
        ps_model = new_booster().fit(data.loc[train_ids, W],
                                     data.loc[train_ids, "A"])

        out["ps"][test_ids] = ps_model.predict_proba(data.loc[test_ids, W])[:, 1]
        take = np.isin(grid_id, test_ids)
        test_grid = grid_df.loc[take]
        for a in (0, 1):
            ga = test_grid.assign(A=a)[feats]
            # back to one row per patient and one column per interval
            haz_p = haz_model.predict_proba(ga)[:, 1].reshape(K, len(test_ids))
            cen_p = cens_model.predict_proba(ga)[:, 1].reshape(K, len(test_ids))
            out[("haz", a)][test_ids] = haz_p.T
            out[("cens", a)][test_ids] = cen_p.T

    # Boosted probabilities can sit at the very edge of [0, 1]; bound them so
    # that the inverse weights in the clever covariate stay finite.
    for key in [("haz", 0), ("haz", 1), ("cens", 0), ("cens", 1)]:
        out[key] = np.clip(out[key], 0.001, 0.999)
    out["ps"] = np.clip(out["ps"], 0.025, 0.975)
    return out


# Compare this to Box B.5's result: a more flexible (gradient boosting)
# nuisance fit typically trades a smaller bias for a larger standard error
# (the cross-fitted ensemble is "adaptive enough" that its influence curve
# has more sampling variability), which is the central practical tradeoff
# TMLE-with-machine-learning asks the analyst to navigate.
tmle_ml = tmle_rmst(d, nuisances_boosting(d, long, grid))
show({"dRMST": tmle_ml["dRMST"], "SE": tmle_ml["se"]})
print("95%% CI = (%.3f, %.3f)" % (tmle_ml["lo"], tmle_ml["hi"]))


# Box B.7: the truth in closed form and a summary of every method 
# The data-generating process is known, so the truth needs no estimation.
# S_a(t) = E[exp(-lambda_a t^shape)] and the restricted mean has a closed form
# in terms of the regularised lower incomplete gamma function.

def true_surv(lam, t):
    """Counterfactual survival at time t, averaged over the cohort."""
    return float(np.mean(np.exp(-lam * t ** shape)))


def true_rmst(lam):
    """Counterfactual RMST over [0, tau], averaged over the cohort."""
    per_patient = (lam ** (-1 / shape) * gamma(1 + 1 / shape)
                   * gammainc(1 / shape, lam * tau ** shape))
    return float(np.mean(per_patient))


pop = sim_data(n=400000, seed=99)          # population = a very large draw, so its
                                            # truth is essentially exact, unlike
                                            # "Truth (realized cohort)" below, which
                                            # is computed in the n = 2000 sample and so
                                            # carries a little Monte Carlo noise of its own

rows = [
    ("Truth (realized cohort)", true_surv(d["lam0"], 3), true_surv(d["lam1"], 3),
     true_rmst(d["lam1"]) - true_rmst(d["lam0"])),
    ("Truth (population)", true_surv(pop["lam0"], 3), true_surv(pop["lam1"], 3),
     true_rmst(pop["lam1"]) - true_rmst(pop["lam0"])),
    ("Naive Kaplan-Meier", s_at(naive0, 3), s_at(naive1, 3),
     rmst(naive1) - rmst(naive0)),
    ("IPTW + IPCW", s_at(iptw0, 3), s_at(iptw1, 3), rmst(iptw1) - rmst(iptw0)),
    ("g-formula (discrete time)", s_at(gf0, 3), s_at(gf1, 3),
     rmst_trap(gf1) - rmst_trap(gf0)),
    ("TMLE (logistic)", tmle_glm["S0_3"], tmle_glm["S1_3"], tmle_glm["dRMST"]),
    ("TMLE (cross-fitted boosting)", tmle_ml["S0_3"], tmle_ml["S1_3"],
     tmle_ml["dRMST"]),
]

print("%-30s %7s %7s %7s" % ("", "S0_3", "S1_3", "dRMST"))
for name, s0, s1, drmst in rows:
    print("%-30s %7.3f %7.3f %7.3f" % (name, s0, s1, drmst))
