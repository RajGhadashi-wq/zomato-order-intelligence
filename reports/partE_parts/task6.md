## Task 6: Responsible AI

### (i) Fairness by city (cancellation-risk model, test set, threshold 0.12)

| City | Orders | Cancelled | Actual rate | Selection rate | True-positive rate (95% interval) | False-positive rate | Precision |
|---|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.064 | 0.147 | 0.455 (0.30 to 0.62) | 0.126 | 0.197 |
| Delhi | 450 | 25 | 0.056 | 0.118 | 0.480 (0.30 to 0.67) | 0.096 | 0.226 |
| Hyderabad | 426 | 29 | 0.068 | 0.138 | 0.655 (0.47 to 0.80) | 0.101 | 0.322 |
| Mumbai | 525 | 29 | 0.055 | 0.179 | 0.621 (0.44 to 0.77) | 0.153 | 0.191 |
| Pune | 473 | 41 | 0.087 | 0.129 | 0.512 (0.36 to 0.66) | 0.093 | 0.344 |

- **Demographic-parity difference** (largest minus smallest selection rate): **0.061** (Mumbai 0.179
  against Delhi 0.118).
- **Equal-opportunity difference** (largest minus smallest true-positive rate): **0.201**.
- **Selection-rate ratio** (lowest selection rate divided by the highest): **0.658**. The ratio is below 0.80, so the model is flagged by this rule (the limit is 0.80).

**Interpretation.** The selection rates follow the actual cancellation rates only loosely, and a difference in selection rate is not
unfair in itself, because the cities differ in distance, rider load and payment mix; the table therefore shows the actual rate
next to it. Each city has only 25 to 41 cancelled orders in the test set, so a true-positive rate rests on about
25 events and its 95 percent interval is 0.29 to 0.36 wide. The five true-positive-rate intervals share a common range, so the data do not show that the model detects cancellations better in one city than in another. The differences above are therefore
a reason to keep watching, not a proof of bias, and the same table should be rerun on every release.

**Mitigation and its trade-off.** One mitigation is to choose a separate threshold for each city, on training out-of-fold
predictions, so that the selection rates (or true-positive rates) are equal. The trade-off: the total expected cost rises
because some cities get thresholds away from their cost-optimal value, more false alarms fall on some customers, each threshold
is estimated from only about 125 training cancellations per city and is noisy, and treating customers
differently by location can itself be unacceptable. A milder alternative is to keep one threshold and act only when the ratio
falls below 0.80 in the weekly check.

### (ii) Privacy

Every column of the six generated CSV files and every key of the two JSON files is classified below (the script asserts that no
column or key is missing; `train.csv`, `test.csv` and their imputed copies contain the columns of `orders.csv` plus the derived
flag `is_value_outlier`, and are classified the same way). A **direct identifier** points to one person or one order on its own,
a **quasi-identifier** can single a person out in combination with other columns, and **non-identifying** columns do not.
(7 direct identifiers, 10 quasi-identifiers, 21 non-identifying.)

| File | Column or key | Class | Reason |
|---|---|---|---|
| orders.csv | order_id | direct identifier | unique reference of one order; with the order system it leads to one customer |
| orders.csv | customer_id | direct identifier | stable key that points to one person |
| orders.csv | restaurant_id | non-identifying | identifies a business, not a person |
| orders.csv | order_ts | quasi-identifier | exact order time; with city and distance it can single out an order |
| orders.csv | city | quasi-identifier | coarse location of the customer |
| orders.csv | items | non-identifying | basket size; only extreme baskets are unusual |
| orders.csv | order_value_inr | quasi-identifier | unusual basket values can single out an order |
| orders.csv | distance_km | quasi-identifier | a precise distance to the restaurant narrows down the delivery address |
| orders.csv | prep_time_min | non-identifying | kitchen operations measure |
| orders.csv | rider_load | non-identifying | rider operations measure |
| orders.csv | weather | non-identifying | public condition |
| orders.csv | payment_mode | non-identifying | four common categories |
| orders.csv | promo_used | non-identifying | binary flag |
| orders.csv | delivery_time_min | non-identifying | service outcome |
| orders.csv | cancelled | non-identifying | service outcome |
| orders.csv | refund_issued | non-identifying | service outcome |
| restaurants.csv | restaurant_id | non-identifying | identifies a business, not a person |
| restaurants.csv | cuisine | non-identifying | business attribute |
| restaurants.csv | rating | non-identifying | business attribute |
| restaurants.csv | avg_prep_min | non-identifying | business attribute |
| restaurants.csv | price_tier | non-identifying | business attribute |
| customers.csv | customer_id | direct identifier | stable key that points to one person |
| customers.csv | city | quasi-identifier | coarse location of the customer |
| customers.csv | monthly_orders | quasi-identifier | behavioural profile; precise values combined with city can single out a customer |
| customers.csv | avg_order_value_inr | quasi-identifier | behavioural profile; precise values combined with city can single out a customer |
| customers.csv | promo_share | quasi-identifier | behavioural profile; precise values combined with city can single out a customer |
| customers.csv | late_night_share | quasi-identifier | behavioural profile that also says something private about a person's habits |
| interactions.csv | user_id | direct identifier | panel id of one person; it is not the customer_id of customers.csv but is still a stable key |
| interactions.csv | restaurant_id | non-identifying | identifies a business, not a person |
| interactions.csv | rating | quasi-identifier | the set of restaurants a user rated and how is a known re-identification fingerprint |
| tickets.csv | ticket_id | direct identifier | unique reference of one complaint |
| tickets.csv | text | direct identifier | free text can contain names, phone numbers or addresses; treated as a direct identifier and screened |
| tickets.csv | category | non-identifying | one of six complaint types |
| anomaly_truth.csv | order_id | direct identifier | unique reference of one order |
| help_center.json | doc_id | non-identifying | policy reference |
| help_center.json | text | non-identifying | public policy text |
| golden_set.json | question | non-identifying | synthetic test question; real customer questions could contain personal details |
| golden_set.json | expected_doc_id | non-identifying | policy reference |

**Pseudonymisation versus anonymisation.** Pseudonymisation replaces a direct identifier with a stable token (for example a keyed
hash), so records can still be linked, but whoever holds the key or other data can reverse or re-link them; anonymisation removes
or generalises identifiers so that no individual can be re-identified by any reasonably likely means, and it cannot be undone.

**Prediction logs.** They should store **no identifiers at all**: monitoring needs only the endpoint, model version, prediction,
confidence and latency, and that is all the logs of task 4 contain (no customer_id, order_id, request body or message text). If
linking a logged prediction to an order is ever needed for debugging, store a pseudonym (a keyed hash of the order id, with the key
kept outside the log) and delete it after a short retention period; fully anonymous logs are not possible when the order id is kept.

### (iii) Documentation

`docs/model_card_eta.md` and `docs/model_card_cancel_risk.md` give the intended use, training data, metrics overall and by segment,
limitations and ethical considerations of each model. `docs/decisions.md` holds five decision records (context, decision,
consequence) and a risk register of six risks.

### (iv) Human oversight

The cancel-risk probability is split into three bands. The lower threshold is the cost-optimal threshold 0.12 of the Stage 2
cost sweep. The upper threshold 0.43 is the first threshold above it at which at least half of the flagged training orders
(out-of-fold, at least 30 orders) were really cancelled: above it a flag is more likely right
than wrong, which justifies a more expensive human call. Volumes are per 1,000 orders of the test set.

| Band | Cancellation probability | Action | Orders per 1,000 | Actual cancellation rate in the band | Action cost per 1,000 orders (INR) | Cancelled orders per 1,000 | Cost of those cancellations if nobody acts (INR per 1,000 orders) |
|---|---|---|---|---|---|---|---|
| 1 | below 0.12 | No action | 857 | 0.035 | 0 | 30.1 | 3612 |
| 2 | 0.12 to below 0.43 | Proactive confirmation message | 130 | 0.213 | 1944 | 27.6 | 3311 |
| 3 | 0.43 and above | Human support call | 14 | 0.576 | 828 | 7.9 | 953 |

The unit costs are INR 15 per confirmation message (the false-positive cost of the brief) and **INR 60 per
human support call, which is an assumption** that should be replaced by the real cost. **Cost implication:** the two actions cost
INR 2772 per 1,000 orders, while the cancellations in bands 2 and 3 would cost INR 4264 per 1,000 orders if
nobody acted, so the policy pays off if the actions prevent at least 65% of those cancellations. Humans stay in the loop
for band 3 only: an agent reviews the order, can override the flag, and no flag ever cancels an order automatically; the weekly
fairness table and the drift check are reviewed by a person.
