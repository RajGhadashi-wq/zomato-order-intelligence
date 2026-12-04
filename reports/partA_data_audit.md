# Part A: Data audit

## Cleaning step log

| Step | Rows | Missing cells |
|---|---|---|
| raw | 12400 | 1245 |
| 1 remove duplicates | 12000 | 1200 |
| 2 standardise strings | 12000 | 1440 |
| 3 fix types | 12000 | 1440 |
| 4 remove impossible values | 11960 | 1437 |

## Task 4: split, outliers and imputation

| Item | Train | Test |
|---|---|---|
| Rows | 9568 | 2392 |
| Outliers flagged | 124 | 30 |
| Missing cells after imputation | 0 | 0 |

Outlier fences (training set only): -589.0 to 2059.0

Imputation values (training set only): {'distance_km': 3.56, 'prep_time_min': 18.2, 'rider_load': 2.0}, weather mode = clear

## Task 5: merged tables

### (a) By city and weather

| city | weather | mean_delivery_min | orders | cancel_rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.683 | 1332 | 0.059 |
| Bengaluru | heavy_rain | 65.616 | 140 | 0.164 |
| Bengaluru | rain | 57.988 | 420 | 0.052 |
| Delhi | clear | 51.388 | 1304 | 0.052 |
| Delhi | heavy_rain | 64.714 | 149 | 0.134 |
| Delhi | rain | 57.213 | 409 | 0.046 |
| Hyderabad | clear | 51.418 | 1249 | 0.057 |
| Hyderabad | heavy_rain | 65.839 | 119 | 0.118 |
| Hyderabad | rain | 56.65 | 365 | 0.063 |
| Mumbai | clear | 51.495 | 1502 | 0.073 |
| Mumbai | heavy_rain | 64.611 | 186 | 0.134 |
| Mumbai | rain | 58.15 | 431 | 0.074 |
| Pune | clear | 51.621 | 1372 | 0.051 |
| Pune | heavy_rain | 67.694 | 162 | 0.16 |
| Pune | rain | 57.215 | 428 | 0.056 |

### (b) Share of orders above 60 minutes, by city

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.29 |
| Delhi | 30.72 |
| Hyderabad | 29.2 |
| Mumbai | 30.11 |
| Pune | 30.02 |

## Task 6: NumPy exercise

### (a) Percent of orders above 60 minutes, by city

| city | pct_over_60 |
|---|---|
| Bengaluru | 30.29 |
| Delhi | 30.72 |
| Hyderabad | 29.20 |
| Mumbai | 30.11 |
| Pune | 30.02 |

### (b) Mean delivery time (min) by city and weather

| city | clear | heavy_rain | rain |
|---|---|---|---|
| Bengaluru | 51.68 | 65.62 | 57.99 |
| Delhi | 51.39 | 64.71 | 57.21 |
| Hyderabad | 51.42 | 65.84 | 56.65 |
| Mumbai | 51.50 | 64.61 | 58.15 |
| Pune | 51.62 | 67.69 | 57.22 |

Maximum absolute difference from pandas: (a) 0.00e+00, (b) 2.84e-14

## Task 7: Exploratory analysis (training set)

### Skewness before and after log1p

| feature | skew_before | skew_after_log |
|---|---|---|
| delivery_time_min | 0.717 | -0.073 |
| order_value_inr | 10.578 | 0.674 |

### Three features most correlated with delivery_time_min (Pearson)

| feature | correlation |
|---|---|
| distance_km | 0.782 |
| prep_time_min | 0.37 |
| rider_load | 0.191 |

### Data-quality table

| Dimension | Concrete defect | Rows affected | Fixed by |
|---|---|---|---|
| Accuracy | impossible values: items equal to 0 and negative distance_km | 40 | Cleaning step 4 |
| Completeness | missing cells in distance_km, prep_time_min, rider_load and weather (including the text NA) | 1440 | Step 2 (NA to missing), then imputation in task 4 |
| Consistency | two date formats, city case and spelling variants, order value stored as text | 2400 dates, 1438 cities, 1200 values | Steps 2 and 3 |
| Timeliness | timestamps outside 2026-01-01 to 2026-04-30 or in the future | 0 | None needed |

## Task 8: Hypothesis tests (training set, alpha = 0.05)

### Test 1: delivery time in clear vs rain weather

- Normality (Shapiro-Wilk, 500 random rows each, seed 42): clear W = 0.9658, p = 2.175e-09; rain W = 0.9823, p = 9.232e-06.
- Choice: Mann-Whitney U test, because at least one sample fails the normality check (p < 0.05), so a rank-based test is safer than the t-test.
- H0: delivery time in clear and rain weather has the same centre (no difference).
- H1: delivery time differs between clear and rain weather.
- Test statistic = 89128.5000, p-value = 3.996e-15, alpha = 0.05.
- Decision: Rain orders take a different time than clear-weather orders, so the ETA shown to customers must account for weather.

### Test 2: delivery time across the five cities

- Choice: Kruskal-Wallis test (step 1 normality check argues against ANOVA).
- H0: all five cities have the same centre of delivery time.
- H1: at least one city differs.
- Test statistic = 2.9936, p-value = 0.5589, alpha = 0.05.
- Decision: Delivery time does not differ significantly between cities, so city alone does not justify city-specific ETAs.

### Test 3: payment_mode and cancelled (chi-square test of independence)

- H0: payment mode and cancellation are independent.
- H1: payment mode and cancellation are associated.
- Chi-square = 182.2249, degrees of freedom = 3, p-value = 2.917e-39, alpha = 0.05.
- Decision: Payment mode and cancellation are associated, so payment mode is worth including in the cancellation-risk model.
- A significant association does not prove that payment mode causes cancellation, because other factors such as order value or distance may drive both.

Observed counts:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected counts under independence:

| payment_mode | 0 | 1 |
|---|---|---|
| card | 1810.3 | 126.7 |
| cod | 1701.9 | 119.1 |
| upi | 4577.5 | 320.5 |
| wallet | 852.3 | 59.7 |

### Test 4: 95% confidence interval for mean delivery_time_min

- n = 9568, mean = 53.917, s = 14.557, interval = 53.917 +/- 1.96 x 14.557 / sqrt(9568) = [53.625, 54.208] minutes.
- Interpretation: if we repeated the sampling many times, about 95 percent of intervals built this way would contain the true mean delivery time; it is not a 95 percent chance for this one interval.
- Type I error: concluding that clear and rain delivery times differ when they really do not (acting on a false alarm). Type II error: failing to detect a real difference between clear and rain delivery times (missing a real weather effect) in test 1.

