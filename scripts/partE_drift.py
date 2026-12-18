"""Task 5: drift of the test set and of a shifted copy of it against the training set (the reference).
Run from the repository root: PYTHONPATH=. python scripts/partE_drift.py"""
import os

import numpy as np
import pandas as pd

from mlops.drift import NUMERIC_INPUTS, categorical_psi, drift_table

os.makedirs("reports/partE_parts", exist_ok=True)
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

# the shifted copy of the test set: distance_km + 4, and other weather rows relabelled heavy_rain until it is 25 percent
shifted = test.copy()
shifted["distance_km"] = shifted["distance_km"] + 4
target = int(round(0.25 * len(shifted)))
already = int((shifted["weather"] == "heavy_rain").sum())
candidates = np.flatnonzero((shifted["weather"] != "heavy_rain").to_numpy())        # clear, rain and missing
chosen = np.random.default_rng(42).choice(candidates, size=target - already, replace=False)
shifted.loc[shifted.index[chosen], "weather"] = "heavy_rain"
assert int((shifted["weather"] == "heavy_rain").sum()) == target
print(f"reference {len(train)} rows | test {len(test)} rows | missing weather: reference {int(train['weather'].isna().sum())}, "
      f"test {int(test['weather'].isna().sum())}")
print(f"heavy_rain in the test set: {already} of {len(test)} ({already / len(test):.1%}); relabelled {len(chosen)} rows "
      f"to reach {target} ({target / len(shifted):.0%})")

tab_a, tab_b = drift_table(train, test), drift_table(train, shifted)


def table_md(rows):
    def f(v, spec):
        return "-" if v is None else format(v, spec)
    return ("| Feature | Bins used | KS statistic | KS p-value | PSI | Status |\n|---|---|---|---|---|---|\n" + "\n".join(
        f"| {r['feature']} | {r['bins']} | {f(r['ks_stat'], '.4f')} | {f(r['ks_p'], '.3g')} | {r['psi']:.4f} | {r['status']} |"
        for r in rows))


for title, tab in (("(a) test set against the training set", tab_a), ("(b) shifted test set against the training set", tab_b)):
    print(title)
    for r in tab:
        ks = "" if r["ks_stat"] is None else f" | KS {r['ks_stat']:.4f} (p {r['ks_p']:.3g})"
        print(f"  {r['feature']:44s} bins {r['bins']:2d} | PSI {r['psi']:.4f} -> {r['status']}{ks}")

_, ce, ca_a = categorical_psi(train["weather"], test["weather"])
_, _, ca_b = categorical_psi(train["weather"], shifted["weather"])
cat_md = ("| Weather category | Training set (reference) | Test set | Shifted test set |\n|---|---|---|---|\n" + "\n".join(
    f"| {c} | {ce[i]} ({ce[i] / ce.sum():.1%}) | {ca_a[i]} ({ca_a[i] / ca_a.sum():.1%}) | {ca_b[i]} ({ca_b[i] / ca_b.sum():.1%}) |"
    for i, c in enumerate(["clear", "rain", "heavy_rain", "missing"])))


def flagged(tab, lo, hi):
    return [r["feature"].split(" ")[0] for r in tab if lo <= r["psi"] <= hi and (hi is None or True)]


sig_a = [r["feature"].split(" ")[0] for r in tab_a if r["psi"] > 0.2]
mon_a = [r["feature"].split(" ")[0] for r in tab_a if 0.1 <= r["psi"] <= 0.2]
sig_b = [r["feature"].split(" ")[0] for r in tab_b if r["psi"] > 0.2]
dist_b = next(r for r in tab_b if r["feature"] == "distance_km")
print("unshifted: significant", sig_a or "none", "| monitor", mon_a or "none")
print("shifted: significant", sig_b or "none")

with open("reports/partE_parts/task5.md", "w", encoding="utf-8") as f:
    f.write(f"""## Task 5: Drift detection

**Method** (`mlops/drift.py`). The reference is `data/train.csv` ({len(train)} rows). For each of the six numeric inputs in use
(`items`, `order_value_inr`, `distance_km`, `prep_time_min`, `rider_load`, `promo_used`) the code computes the two-sample
Kolmogorov-Smirnov test and the Population Stability Index (PSI): 10 bins whose edges are the reference quantiles, 1e-4 added
to the share of an empty bin, and PSI = the sum over bins of (actual share - expected share) x ln(actual share / expected
share). Features with few distinct values have coinciding quantile edges; the duplicates are dropped and the number of bins
actually used is reported (`promo_used` collapses to a single bin, so its PSI is 0 by construction). Missing numeric values
are ignored. For the categorical weather the PSI is computed over four categories (clear, rain, heavy_rain and missing; a
missing value is its own category). All six numeric inputs and the weather are inputs of both models, so none is marked "not
a model feature". Status: PSI below 0.1 is no drift, 0.1 to 0.2 is monitor, above 0.2 is significant drift.

**Data sets.** (a) `data/test.csv` ({len(test)} rows). (b) A shifted copy of the test set: `distance_km` increased by 4, and
rows of every other weather value (clear, rain and missing) relabelled `heavy_rain` at random (seed 42) until `heavy_rain`
makes up exactly 25 percent of the rows ({target} of {len(shifted)}): {already} rows were already `heavy_rain`
({already / len(test):.1%}), so {len(chosen)} were relabelled.

{cat_md}

**(a) Test set against the training set**

{table_md(tab_a)}

**(b) Shifted test set against the training set**

{table_md(tab_b)}

**Reading the tables.** (a) Features with significant drift (PSI above 0.2): {sig_a or "none"}; features to monitor
(0.1 to 0.2): {mon_a or "none"}. The test set is a random split of the same data, so no real drift is expected, and a
KS p-value below 0.05 for an occasional feature is what chance alone produces when six features are tested.
(b) Significant drift (PSI above 0.2): {sig_b or "none"}. `distance_km` reaches a PSI of {dist_b['psi']:.2f} (KS statistic
{dist_b['ks_stat']:.2f}) because a shift of 4 km moves most of the distribution out of the reference bins. With thousands
of rows the KS test calls even tiny differences significant, so the PSI, which measures the size of the shift, is the better
basis for a retraining decision.

**Retraining rule.** Retrain when any model input shows significant drift (PSI above 0.2) in two consecutive weekly checks,
or when the precision-recall AUC on newly labelled orders falls below twice the positive rate; a PSI between 0.1 and 0.2
only triggers a closer look and more frequent checks. A retrained model replaces the current one only after it passes the
release gates of task 3.
""")
print("wrote reports/partE_parts/task5.md")