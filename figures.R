## =============================================================================
##  Box 18: Figures 1 and 2
##  Figure 1 is the causal diagram of the simulation.  Figure 2 summarises the
##  replication study of Box 17, so run replicate_simulation.R first: it writes
##  sim_results.rds.
## =============================================================================
suppressMessages({library(ggplot2); library(gridExtra)})
dir.create("figures", showWarnings = FALSE)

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
  geom_segment(data = black, aes(x = x1, y = y1, xend = x2, yend = y2),
               inherit.aes = FALSE, arrow = arw, linewidth = .5, colour = "grey15") +
  geom_segment(data = grey, aes(x = x1, y = y1, xend = x2, yend = y2),
               inherit.aes = FALSE, arrow = arw, linewidth = .4, colour = "grey58") +
  geom_label(aes(label = label, fill = role), size = 2.3, colour = "grey10",
             label.padding = unit(0.28, "lines"), label.r = unit(0.35, "lines")) +
  scale_fill_manual(values = cols) + xlim(-0.95, 5.35) + ylim(-0.35, 3.45) +
  theme_void() + theme(legend.position = "none")
ggsave("figures/fig1_dag.png", fig1, width = 4.6, height = 3.0, dpi = 320)

# Figure 2: the replication study.  Panel A averages each method's survival
# curve over the 200 cohorts, which removes sampling noise and leaves the bias;
# panel B shows the whole sampling distribution of the RMST difference.
sim  <- readRDS("sim_results.rds")
shape <- 1.25                                    # as in Box 1
grid <- sim$edges; meth <- names(sim$res[[1]]$dRMST)
mean_curve <- function(arm) Reduce(`+`, lapply(sim$res, `[[`, arm)) / length(sim$res)
S_true_vec <- function(lam) sapply(grid, function(t) mean(exp(-lam * t^shape)))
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
  geom_line(data = truth_df, aes(time, surv, linetype = arm), inherit.aes = FALSE,
            colour = "black", linewidth = 1.0, alpha = 0.8) +
  geom_line(linewidth = 0.7) + scale_colour_manual(values = cols2, guide = "none") +
  scale_linetype_manual(values = c(untreated = "22", treated = "solid")) +
  facet_wrap(~ method, nrow = 2) +
  labs(x = "Years since diagnosis", y = "Survival probability", linetype = NULL,
       subtitle = "black: truth",
       title = "A  Mean estimated survival curves over 200 cohorts, by method") +
  theme_minimal(base_size = 8) +
  theme(strip.text = element_text(size = 7, face = "bold"),
        panel.spacing = unit(0.6, "lines"), legend.position = "bottom")
est <- data.frame(dRMST = as.vector(t(sapply(sim$res, `[[`, "dRMST"))),
                  method = factor(rep(meth, each = length(sim$res)),
                                  levels = rev(meth)))
fig2b <- ggplot(est, aes(dRMST, method, colour = method)) +
  geom_vline(xintercept = sim$truth, linetype = "dashed") +
  geom_jitter(height = 0.18, size = 0.5, alpha = 0.35) +
  stat_summary(fun = mean, geom = "point", size = 2.6, shape = 18, colour = "black") +
  geom_boxplot(fill = NA, outlier.shape = NA, width = 0.55, linewidth = 0.4) +
  scale_colour_manual(values = cols2, guide = "none") +
  labs(x = "Difference in RMST over 5 years (years)", y = NULL,
       title = "B  Sampling distribution of the estimate",
       subtitle = paste0("dashed line: population value ", round(sim$truth, 3),
                         " years; diamond: mean")) +
  theme_minimal(base_size = 9)
ggsave("figures/fig2_estimates.png", arrangeGrob(fig2a, fig2b, nrow = 1,
       widths = c(1.65, 1)), width = 13.5, height = 4.6, dpi = 320)
list.files("figures")
