## =============================================================================
##  Box 19: Figures 1 and 2
##  Figure 1 is the causal diagram of the simulation.  Figure 2 summarises the
##  replication study of Box 18, so run replicate_simulation.R first: it writes
##  sim_results.rds.
##
##  This script uses ggplot2 (the standard R plotting grammar: you build a
##  plot by ADDING layers with `+`, each layer a geom_*() for how to draw
##  the data plus optional aes() mappings from data columns to visual
##  properties like x/y position, colour, or linetype) and gridExtra (for
##  arranging two separate ggplot objects side by side in one saved image).
## =============================================================================
suppressMessages({library(ggplot2); library(gridExtra)})
dir.create("figures", showWarnings = FALSE)

## --- Figure 1: the causal diagram --------------------------------------------
## Drawn by hand with raw (x, y) coordinates rather than a DAG-drawing
## package, so that the layout matches the manuscript figure exactly. Node
## positions are in `nodes`; each row of `black`/`grey` is one ARROW, given
## as a start point (x1, y1) and an end point (x2, y2) -- ggplot2's
## geom_segment() draws exactly one line segment per row of its data.
# Figure 1: the causal diagram.  Nodes are placed by hand; black arrows are the
# paths into the treatment, grey arrows those into the event and the censoring.
nodes <- data.frame(
  x = c(0.00, 1.75, 1.75, 4.40, 4.40), y = c(1.50, 2.90, 0.15, 2.30, 0.50),
  label = c("D\ndeprivation",
            "L\nage, sex, stage, comorbidity,\nemergency presentation, screening",
            "A\ntreatment", "T\ndeath", "C\ncensoring"),
  role = c("deprivation", "covariates", "treatment", "outcome", "censoring"))
black <- data.frame(x1 = c(0.15, 0.15, 1.75, 2.25), y1 = c(1.78, 1.22, 2.52, 0.33),
                    x2 = c(0.95, 1.29, 1.75, 4.05), y2 = c(2.52, 0.43, 0.45, 2.02))
grey  <- data.frame(x1 = c(0.66, 0.66, 2.60, 2.90), y1 = c(1.62, 1.38, 3.05, 2.75),
                    x2 = c(4.08, 3.92, 4.20, 4.25), y2 = c(2.18, 0.62, 2.58, 0.80))
cols <- c(deprivation = "#f4c7c3", covariates = "#cfe2f3", treatment = "#fce5cd",
          outcome = "#d9ead3", censoring = "#e8e8e8")
arw <- arrow(length = unit(0.09, "inches"))
fig1 <- ggplot(nodes, aes(x, y)) +
  # inherit.aes = FALSE: these two geom_segment() layers use their OWN data
  # (black/grey, with different column names: x1/y1/x2/y2) instead of the
  # nodes/x/y mapping set up in ggplot() above -- without inherit.aes = FALSE,
  # ggplot2 would try to apply the top-level aes(x, y) to this different data
  # and fail, because `black`/`grey` don't have columns literally named x/y.
  geom_segment(data = black, aes(x = x1, y = y1, xend = x2, yend = y2),
               inherit.aes = FALSE, arrow = arw, linewidth = .5, colour = "grey15") +
  geom_segment(data = grey, aes(x = x1, y = y1, xend = x2, yend = y2),
               inherit.aes = FALSE, arrow = arw, linewidth = .4, colour = "grey58") +
  geom_label(aes(label = label, fill = role), size = 2.3, colour = "grey10",
             label.padding = unit(0.28, "lines"), label.r = unit(0.35, "lines")) +
  scale_fill_manual(values = cols) + xlim(-0.95, 5.35) + ylim(-0.35, 3.45) +
  theme_void() + theme(legend.position = "none")   # theme_void(): no axes, no grid --
                                                 # appropriate for a diagram, not a
                                                 # data plot
ggsave("figures/fig1_dag.png", fig1, width = 4.6, height = 3.0, dpi = 320)

## --- Figure 2: the replication study ------------------------------------------
## Panel A averages each method's survival curve over the 200 cohorts, which
## removes sampling noise and leaves the bias (averaging over many noisy
## estimates of the same curve converges to the curve's expectation, i.e.
## what the method gets right or wrong SYSTEMATICALLY); Panel B shows the
## whole sampling distribution of the RMST difference, i.e. the noise that
## Panel A's averaging removed, displayed explicitly instead.
# Figure 2: the replication study.  Panel A averages each method's survival
# curve over the 200 cohorts, which removes sampling noise and leaves the bias;
# panel B shows the whole sampling distribution of the RMST difference.
sim  <- readRDS("sim_results.rds")              # the object replicate_simulation.R saved:
                                                 # a list with one element per replicate
                                                 # (sim$res), plus summary fields
shape <- 1.25                                    # as in Box 1
grid <- sim$edges; meth <- names(sim$res[[1]]$dRMST)   # method names, read off the
                                                 # first replicate (every replicate has
                                                 # the same six methods, in the same order)
# mean_curve(): average a given field ("S0" or "S1", each a methods x grid
# matrix) ACROSS the 200 replicates. Reduce(`+`, list_of_matrices) adds all
# 200 matrices together elementwise; dividing by their count gives the mean
# matrix -- this is just colMeans() generalized to a list of matrices instead
# of a single matrix of vectors.
mean_curve <- function(arm) Reduce(`+`, lapply(sim$res, `[[`, arm)) / length(sim$res)
S_true_vec <- function(lam) sapply(grid, function(t) mean(exp(-lam * t^shape)))
# Reshape the two methods x grid mean-curve matrices (one for untreated, one
# for treated) into "long" (tidy) format -- one row per (time, method, arm)
# combination -- which is the data shape ggplot2 expects: each AESTHETIC
# (x = time, y = surv, colour = method, linetype = arm) maps to its own column.
tidy <- do.call(rbind, lapply(c("S0", "S1"), function(arm) {
  M <- mean_curve(arm)
  data.frame(time = rep(grid, each = length(meth)), surv = as.vector(M),
             method = factor(rep(meth, times = length(grid)), levels = meth),
             arm = ifelse(arm == "S0", "untreated", "treated"))
}))
truth_df <- rbind(
  data.frame(time = grid, surv = S_true_vec(sim$pop_lam0), arm = "untreated"),
  data.frame(time = grid, surv = S_true_vec(sim$pop_lam1), arm = "treated"))
cols2 <- setNames(c("#d62728", "#1f77b4", "#2ca02c", "#9467bd", "#ff7f0e",
                    "#17becf"), meth)
fig2a <- ggplot(tidy, aes(time, surv, colour = method, linetype = arm)) +
  # The true curve (black, from the closed-form DGP, not an estimate) drawn
  # FIRST so the estimated curves are plotted on top of it -- in ggplot2,
  # layers added later in the `+` chain are drawn on top of earlier ones.
  geom_line(data = truth_df, aes(time, surv, linetype = arm), inherit.aes = FALSE,
            colour = "black", linewidth = 1.0, alpha = 0.8) +
  geom_line(linewidth = 0.7) + scale_colour_manual(values = cols2, guide = "none") +
  scale_linetype_manual(values = c(untreated = "22", treated = "solid")) +
  # facet_wrap(): instead of overlaying all six methods' curves in one panel
  # (hard to compare against the black truth curve when lines overlap),
  # split into one small panel PER METHOD, arranged in nrow = 2 rows --
  # ggplot2's standard mechanism for "one subplot per group."
  facet_wrap(~ method, nrow = 2) +
  labs(x = "Years since diagnosis", y = "Survival probability", linetype = NULL,
       subtitle = "black: truth",
       title = "A  Mean estimated survival curves over 200 cohorts, by method") +
  theme_minimal(base_size = 8) +
  theme(strip.text = element_text(size = 7, face = "bold"),   # strip.text: the small
                                                 # method-name label above each facet panel
        panel.spacing = unit(0.6, "lines"), legend.position = "bottom")
# Panel B's data: every replicate's dRMST for every method, in long format
# (one row per replicate x method combination) -- the raw, un-averaged
# estimates that Panel A's mean_curve() deliberately averaged away.
est <- data.frame(dRMST = as.vector(t(sapply(sim$res, `[[`, "dRMST"))),
                  method = factor(rep(meth, each = length(sim$res)),
                                  levels = rev(meth)))   # rev(): so the plotted
                                                 # top-to-bottom order of methods on the
                                                 # y-axis matches Panel A's reading order
fig2b <- ggplot(est, aes(dRMST, method, colour = method)) +
  geom_vline(xintercept = sim$truth, linetype = "dashed") +   # the one known true value
  # Three overlapping geoms show three complementary views of the SAME 200
  # points per method: geom_jitter (every individual replicate, nudged
  # vertically so overlapping points are visible), stat_summary (the mean,
  # a black diamond), and geom_boxplot (quartiles/median, drawn with
  # fill = NA so it doesn't obscure the jittered points underneath it).
  geom_jitter(height = 0.18, size = 0.5, alpha = 0.35) +
  stat_summary(fun = mean, geom = "point", size = 2.6, shape = 18, colour = "black") +
  geom_boxplot(fill = NA, outlier.shape = NA, width = 0.55, linewidth = 0.4) +
  scale_colour_manual(values = cols2, guide = "none") +
  labs(x = "Difference in RMST over 5 years (years)", y = NULL,
       title = "B  Sampling distribution of the estimate",
       subtitle = paste0("dashed line: population value ", round(sim$truth, 3),
                         " years; diamond: mean")) +
  theme_minimal(base_size = 9)
# arrangeGrob() (from gridExtra) combines the two SEPARATE ggplot objects
# (fig2a, fig2b) into one image, side by side, with relative widths
# 1.65 : 1 (Panel A needs more horizontal space because it has six facets).
ggsave("figures/fig2_estimates.png", arrangeGrob(fig2a, fig2b, nrow = 1,
       widths = c(1.65, 1)), width = 13.5, height = 4.6, dpi = 320)
list.files("figures")
