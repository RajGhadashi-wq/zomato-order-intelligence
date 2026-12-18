# Decision records and risk register

## DR-1: Serve the logistic regression, not the neural network, for cancellation risk
- **Context:** on the test set the network reached a cost of INR 5,318 per 1,000 orders and the logistic regression INR 5,230,
  a 1.7 percent difference that is within the noise of 157 test cancellations (decision rule: below 5 percent is a tie).
- **Decision:** serve the logistic regression.
- **Consequence:** no PyTorch at serving time, a 0.003 MB model that can be read coefficient by coefficient, and a threshold
  fitted on all training orders; we give up a possible small gain if the network were tuned further.

## DR-2: Choose the decision threshold by cost, not 0.5
- **Context:** at 0.5 the model flags 22 of 2,392 test orders and costs INR 7,224 per 1,000 orders, hardly better than
  flagging nobody (INR 7,876), because a rare event seldom reaches a probability of 0.5.
- **Decision:** use the threshold 0.12, the cheapest on training out-of-fold predictions under the 120 / 15 cost rule.
- **Consequence:** cost INR 5230 per 1,000 orders and recall 0.54, but only 25% of the flags are real
  cancellations, so the action on a flag must be cheap; the threshold must be re-derived if the costs or the cancellation rate change.

## DR-3: Require every input, including distance_km, in the API
- **Context:** in Stage 1 the 91 test orders without a distance had an RMSE of 13.8 minutes, almost as bad as the baseline.
- **Decision:** the API validates every field with Pydantic, accepts no missing weather or distance, and returns 422 otherwise.
- **Consequence:** clients must send a distance (or fall back to a message of their own); the model is never asked for an
  estimate it handles badly.

## DR-4: Load the support assistant's models lazily
- **Context:** the first `/support/ask` call took about 35 seconds because the embedding model, the cross-encoder and the
  language model were loaded on demand, while the prediction endpoints load their pipelines at start-up.
- **Decision:** keep lazy loading, so that the service starts quickly and `/health` answers at once, and warm the assistant up
  with one call after each deployment.
- **Consequence:** the first real customer request after a restart would be slow if the warm-up were forgotten; a start-up
  warm-up would remove that at the price of a slower start and more memory.

## DR-5: Use a small local language model behind guardrails
- **Context:** the assistant must run on free local resources. A 0.5-billion-parameter model sometimes ignores "say you do not
  know" for near-domain questions (it invented a procedure for rider sign-up in testing).
- **Decision:** guard it with an input check, a similarity threshold, a harmful-content policy and an output guard, and measure
  it with an evaluation that traces failures to their stage.
- **Consequence:** far-domain questions are refused, but near-domain questions can still reach the model; support answers need
  human review before they are used on customers.

## Risk register
| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| Input drift (longer distances, more heavy rain) | Medium | High: wrong estimates and flags | Weekly PSI check and the retraining rule; the release gates block a worse model |
| Assistant invents a policy for a near-domain question | Medium | High: a customer acts on a rule that does not exist | Prompt instruction, similarity guard, evaluation, human review of answers |
| Most flags are false alarms | High | Medium: wasted messages and calls | Cheap action for band 2; human calls only for band 3 |
| Different selection rates between cities | Medium | Medium: unequal treatment | Fairness table on every release; per-city monitoring |
| A model file from an untrusted source is loaded | Low | High: pickles can run code | Load models only from the repository; SHA-256 hashes are recorded in the reports |
| Synthetic data does not match real behaviour | High | High: the figures may not transfer | Re-validate on real data before any real use |
