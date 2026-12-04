import numpy as np
import pandas as pd
from scipy import stats

train = pd.read_csv("data/train_imputed.csv")
ALPHA = 0.05
f = lambda p: f"{p:.4g}"


def md(df):
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(v) for v in r) + " |")
    return "\n".join(lines)


report = ["\n## Task 8: Hypothesis tests (training set, alpha = 0.05)\n"]

# ---------- Test 1: clear vs rain ----------
clear = train.loc[train["weather"] == "clear", "delivery_time_min"].sample(500, random_state=42)
rain = train.loc[train["weather"] == "rain", "delivery_time_min"].sample(500, random_state=42)
sw_c, sw_r = stats.shapiro(clear), stats.shapiro(rain)
both_normal = sw_c.pvalue > ALPHA and sw_r.pvalue > ALPHA

if both_normal:
    t1 = stats.ttest_ind(clear, rain)
    t1_name = "independent two-sample t-test"
else:
    t1 = stats.mannwhitneyu(clear, rain, alternative="two-sided")
    t1_name = "Mann-Whitney U test"

d1 = ("Rain orders take a different time than clear-weather orders, so the ETA shown to customers must account for weather."
      if t1.pvalue < ALPHA else
      "There is no evidence that rain changes delivery time, so no separate weather adjustment is justified by this test.")

report += [
    "### Test 1: delivery time in clear vs rain weather\n",
    f"- Normality (Shapiro-Wilk, 500 random rows each, seed 42): clear W = {sw_c.statistic:.4f}, p = {f(sw_c.pvalue)}; "
    f"rain W = {sw_r.statistic:.4f}, p = {f(sw_r.pvalue)}.",
    f"- Choice: {t1_name}, because " + ("both samples look normal." if both_normal else
        "at least one sample fails the normality check (p < 0.05), so a rank-based test is safer than the t-test."),
    "- H0: delivery time in clear and rain weather has the same centre (no difference).",
    "- H1: delivery time differs between clear and rain weather.",
    f"- Test statistic = {t1.statistic:.4f}, p-value = {f(t1.pvalue)}, alpha = 0.05.",
    f"- Decision: {d1}\n",
]

# ---------- Test 2: five cities ----------
groups = [g["delivery_time_min"].to_numpy() for _, g in train.groupby("city")]
if both_normal:
    t2 = stats.f_oneway(*groups)
    t2_name = "one-way ANOVA"
else:
    t2 = stats.kruskal(*groups)
    t2_name = "Kruskal-Wallis test"
d2 = ("Delivery time differs between at least two cities, so ETA models should use city information."
      if t2.pvalue < ALPHA else
      "Delivery time does not differ significantly between cities, so city alone does not justify city-specific ETAs.")
report += [
    "### Test 2: delivery time across the five cities\n",
    f"- Choice: {t2_name} (step 1 normality check " + ("supports ANOVA)." if both_normal else "argues against ANOVA)."),
    "- H0: all five cities have the same centre of delivery time.",
    "- H1: at least one city differs.",
    f"- Test statistic = {t2.statistic:.4f}, p-value = {f(t2.pvalue)}, alpha = 0.05.",
    f"- Decision: {d2}\n",
]

# ---------- Test 3: payment_mode vs cancelled ----------
obs = pd.crosstab(train["payment_mode"], train["cancelled"])
chi2, p3, dof, exp = stats.chi2_contingency(obs)
exp_df = pd.DataFrame(exp, index=obs.index, columns=obs.columns).round(1)
d3 = ("Payment mode and cancellation are associated, so payment mode is worth including in the cancellation-risk model."
      if p3 < ALPHA else
      "No significant link between payment mode and cancellation was found.")
report += [
    "### Test 3: payment_mode and cancelled (chi-square test of independence)\n",
    "- H0: payment mode and cancellation are independent.",
    "- H1: payment mode and cancellation are associated.",
    f"- Chi-square = {chi2:.4f}, degrees of freedom = {dof}, p-value = {f(p3)}, alpha = 0.05.",
    f"- Decision: {d3}",
    "- A significant association does not prove that payment mode causes cancellation, because other factors such as order value or distance may drive both.\n",
    "Observed counts:\n", md(obs.reset_index()), "", "Expected counts under independence:\n", md(exp_df.reset_index()), "",
]

# ---------- Test 4: 95% confidence interval ----------
x = train["delivery_time_min"]
n, xbar, s = len(x), x.mean(), x.std(ddof=1)
half = 1.96 * s / np.sqrt(n)
lo, hi = xbar - half, xbar + half
report += [
    "### Test 4: 95% confidence interval for mean delivery_time_min\n",
    f"- n = {n}, mean = {xbar:.3f}, s = {s:.3f}, interval = {xbar:.3f} +/- 1.96 x {s:.3f} / sqrt({n}) = [{lo:.3f}, {hi:.3f}] minutes.",
    "- Interpretation: if we repeated the sampling many times, about 95 percent of intervals built this way would contain the true mean delivery time; it is not a 95 percent chance for this one interval.",
    "- Type I error: concluding that clear and rain delivery times differ when they really do not (acting on a false alarm). "
    "Type II error: failing to detect a real difference between clear and rain delivery times (missing a real weather effect) in test 1.\n",
]

print("Test 1:", t1_name, "| stat", round(float(t1.statistic), 4), "| p", f(t1.pvalue),
      "| shapiro p clear/rain", f(sw_c.pvalue), f(sw_r.pvalue))
print("Test 2:", t2_name, "| stat", round(float(t2.statistic), 4), "| p", f(t2.pvalue))
print("Test 3: chi2", round(chi2, 4), "| dof", dof, "| p", f(p3))
print("Test 4: CI", round(lo, 3), "to", round(hi, 3))

path = "reports/partA_data_audit.md"
text = open(path, encoding="utf-8").read().split("\n## Task 8")[0]
open(path, "w", encoding="utf-8").write(text + "\n".join(report) + "\n")
print("Report updated.")