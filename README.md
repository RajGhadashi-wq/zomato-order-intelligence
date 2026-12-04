# zomato-order-intelligence
## Part A: Data foundation and statistical audit

**Goal.** Turn the deliberately dirty `orders.csv` into audited, split and documented
datasets that every later Part reads. All cleaning logic lives in `src/cleaning.py`, and
each task has a runnable script in `scripts/`. The full tables are in
`reports/partA_data_audit.md`.

### Task 1: Repository and data

The repository follows the required layout. `data/generate_data.py` (seed 2026) creates all
data files. Its self-report matches the brief: 12,400 raw order rows, 12,000 unique
`order_id` values, 400 exact duplicates, and a clean cancellation rate of 0.0653.

### Task 2: Cleaning pipeline (`clean_orders` in `src/cleaning.py`)

The raw file is loaded with `keep_default_na=False, na_values=[""]`, so the text `NA` in
`weather` stays text until step 2. Four cleaning steps run in this order, and the row count
and missing-cell count are logged after each one:

| Step | What it does | Rows | Missing cells |
|---|---|---|---|
| raw | file as loaded | 12,400 | 1,245 |
| 1 remove duplicates | drops exact duplicate rows, keeps the first | 12,000 | 1,200 |
| 2 standardise strings | strips spaces, title-cases `city`, maps "Bangalore" to "Bengaluru", turns the text `NA` in `weather` into a real missing value | 12,000 | 1,440 |
| 3 fix types | `order_value_inr` from text such as "INR 1,240" to float; `order_ts` parsed with one explicit format per date style (`%Y-%m-%d %H:%M` and `%d/%m/%Y %H:%M`) | 12,000 | 1,440 |
| 4 remove impossible values | drops rows with `items` equal to 0 or negative `distance_km` | 11,960 | 1,437 |

Notes on the decisions:

- Missing values in `distance_km`, `prep_time_min`, `rider_load` and `weather` are left in
  place at this stage, so they can be imputed after the split.
- The two date formats are parsed separately, because parsing them together would silently
  swap day and month for dates such as 03/02/2026.
- The missing count rises by 240 in step 2, because the text `NA` becomes a real missing value.
- The extreme baskets are not removed. Part C needs them for anomaly detection.

The step log is written to `reports/partA_data_audit.md` by `write_audit_table`.

### Task 3: Assertion checks (`assert_clean`)

Plain `assert` statements run after cleaning and stop the script if a rule is broken:
no duplicate rows, `city` has exactly the five values (Bengaluru, Mumbai, Delhi, Hyderabad,
Pune), `items` is at least 1, `distance_km` is positive wherever present, every `order_ts`
is parsed and lies between 2026-01-01 00:00 and 2026-04-30 23:59, and `order_value_inr`
is numeric. The cleaned data has 11,960 rows.

### Task 4: Split, outlier flags and imputation

The split happens before any statistic is calculated, so the test set stays unseen.

- **Split:** 80% train (9,568 rows) and 20% test (2,392 rows), stratified on `cancelled`,
  seed 42. The cancellation rate is 0.0654 in train and 0.0656 in test, so the rare class
  is balanced across both.
- **Outlier flags:** the interquartile-range fences for `order_value_inr` (Q1 minus 1.5 IQR,
  Q3 plus 1.5 IQR) are computed on the training set only and applied to both sets. The fences
  are -589.0 to 2059.0. The column `is_value_outlier` marks 124 training rows and 30 test
  rows. No rows are deleted.
- **Imputation:** the median (numeric columns) and the mode (`weather`) are learned from the
  training set only, then applied to both. Training medians: `distance_km` 3.56,
  `prep_time_min` 18.2, `rider_load` 2.0. Weather mode: `clear`. After imputation both sets
  have zero missing values (checked by an assertion).
- **Saved files:** `data/train.csv` and `data/test.csv` keep their missing values (the Part B
  pipelines impute inside cross-validation). `data/train_imputed.csv` and
  `data/test_imputed.csv` are the imputed versions.

### Task 5: Merge with restaurants and customers

The imputed training set is left-joined with `restaurants.csv` on `restaurant_id` and then
with `customers.csv` on `customer_id`. The two merges use different indicator names
(`_merge_restaurant` and `_merge_customer`), because pandas raises a `ValueError` if the
second merge reuses the default name. Both tables have a `city` column, so the customer's
city is kept as `city_cust`. Assertions confirm that the row count does not change and that
no order is left without a restaurant or a customer.

Two tables were built from the merged data. Table (a), mean delivery time, order count and
cancellation rate by city and weather, has 15 rows and is in the report. Heavy rain raises the
mean delivery time to about 65 minutes, against about 51 minutes in clear weather, and it
also has the highest cancellation rates (0.118 to 0.164). Table (b) is the percentage of
orders per city with delivery time above 60 minutes:

| City | Percent above 60 minutes |
|---|---|
| Bengaluru | 30.29 |
| Delhi | 30.72 |
| Hyderabad | 29.20 |
| Mumbai | 30.11 |
| Pune | 30.02 |

### Task 6: NumPy exercise

The same two results as in task 5 were recomputed with NumPy arrays and no Python loops over
rows, using Boolean masks and axis operations: the percentage of orders above 60 minutes per
city, and a 5 by 3 matrix of mean delivery time by city and weather. The maximum absolute
difference from the pandas results is 0.0 for the percentages and 2.84e-14 for the matrix,
far below the required 1e-6 (checked by an assertion).

### Task 7: Exploratory analysis (training set)

**Skewness before and after a log transform (`log1p`):**

| Feature | Skew before | Skew after log |
|---|---|---|
| delivery_time_min | 0.717 | -0.073 |
| order_value_inr | 10.578 | 0.674 |

`order_value_inr` is very skewed because of the extreme baskets, and the log transform
reduces its skew a lot. `delivery_time_min` is only mildly skewed and becomes almost
symmetric.

**Three features most correlated with `delivery_time_min` (Pearson):**

| Feature | Correlation |
|---|---|
| distance_km | 0.782 |
| prep_time_min | 0.370 |
| rider_load | 0.191 |

Identifiers and the outcome columns `cancelled` and `refund_issued` are excluded.

**Data-quality table (four dimensions):**

| Dimension | Concrete defect | Rows affected | Fixed by |
|---|---|---|---|
| Accuracy | `items` equal to 0 (25 rows) and negative `distance_km` (15 rows) | 40 | cleaning step 4 |
| Completeness | missing cells in four columns, including the text `NA` | 1,440 | step 2, then imputation |
| Consistency | two date formats, city case and spelling variants, values stored as text | 2,400 dates, 1,438 city values, 1,200 values | steps 2 and 3 |
| Timeliness | timestamps outside the stated window or in the future | 0 | none needed |

### Task 8: Hypothesis tests (training set, significance level 0.05)

| Test | Method and why | Statistic | p-value | Business decision |
|---|---|---|---|---|
| Clear vs rain delivery time | Shapiro-Wilk on 500 random rows per group failed (p = 2.175e-09 and 9.232e-06), so Mann-Whitney U was used instead of the t-test | U = 89128.5 | 3.996e-15 | Rain changes delivery time, so the ETA must account for weather |
| Delivery time across five cities | Kruskal-Wallis, because the normality check argued against ANOVA | H = 2.9936 | 0.5589 | No evidence that cities differ, so city alone does not justify separate ETAs |
| Payment mode and cancellation | chi-square test of independence (observed and expected tables are in the report) | chi-square = 182.2249, df = 3 | 2.917e-39 | Payment mode is associated with cancellation and is worth modelling |
| 95% confidence interval for mean delivery time | mean plus or minus 1.96 s / sqrt(n), with n = 9,568, mean = 53.917, s = 14.557 | not applicable | not applicable | 53.625 to 54.208 minutes |

For each test the report states H0, H1, the test statistic, the p-value, the 0.05 level and
a one-sentence decision. A significant association in the chi-square test does not prove that
payment mode causes cancellation, because other factors such as order value or distance may
drive both. A 95 percent confidence interval means that about 95 percent of intervals built
this way would contain the true mean; it is not a 95 percent chance for this one interval.
A Type I error here would mean concluding that clear and rain delivery times differ when they
do not. A Type II error would mean missing a real weather effect.

### Part A outputs

`reports/partA_data_audit.md`, `data/train.csv`, `data/test.csv`, `data/train_imputed.csv`,
`data/test_imputed.csv`.

### Part A reproduction commands

Run from the repository root with `PYTHONPATH=.` set (PowerShell: `$env:PYTHONPATH="."`).
Each report script rewrites its own section of the audit report, so run them in this order:

```bash
python data/generate_data.py
python scripts/partA_clean_and_audit.py
python scripts/partA_merge_tables.py
python scripts/partA_numpy_exercise.py
python scripts/partA_eda.py
python scripts/partA_hypothesis_tests.py
```
