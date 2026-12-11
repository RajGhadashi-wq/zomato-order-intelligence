# Part B, Stage 3: neural-network challenger (PyTorch)

The network predicts the same event as Stage 2 (`cancelled` = 1) from the same inputs. It reuses the fitted
preprocessing of the saved Stage 2 pipeline (`models/cancel_pipeline.joblib`: `build_features`, imputation, scaling,
one-hot encoding with `drop="first"`), converted to dense float32 arrays, so both models see identical features
(31 columns). That preprocessing was fitted on the training set only and uses no labels. All random seeds
are 42.

## Task 17: Model definition

`CancelMLP` subclasses `nn.Module`. Each hidden linear layer is followed by batch normalisation and then a ReLU;
the output layer has neither. All three linear layers use He (Kaiming) normal initialisation with zero biases,
because a ReLU zeroes about half of its inputs, and a weight variance of 2 / fan-in keeps the size of the signal
stable from layer to layer.

| Layer | Shape | Parameters |
|---|---|---|
| Linear 1 | 31 to 64 | 2048 |
| BatchNorm 1 | 64 | 128 |
| ReLU | 64 | 0 |
| Linear 2 | 64 to 32 | 2080 |
| BatchNorm 2 | 32 | 64 |
| ReLU | 32 | 0 |
| Linear 3 (output, raw logit) | 32 to 1 | 33 |

**Parameter count, two ways.** By formula, the linear layers have 4161 parameters (inputs times outputs
plus biases, summed) and the two batch-norm layers have 192 (a scale and a shift per unit; their running
mean and variance are buffers, not trained parameters), a total of 4353. The sum of
`p.numel()` over `model.parameters()` is 4353. The script asserts that the two are equal.

**He initialisation check.** The standard deviation of the first-layer weights is 1.025 times
sqrt(2 / 31) and that of the second layer is 0.987 times sqrt(2 / 64), both close to 1,
and all biases start at zero.

## Task 18: Loss and optimiser

- **Loss:** `nn.BCEWithLogitsLoss(pos_weight=...)`, the combined logits version of a sigmoid output with binary
  cross-entropy, which is more stable numerically than a separate sigmoid followed by `BCELoss`. The network
  therefore outputs raw logits and the probability is `sigmoid(logit)`.
- **Class weighting:** the positive class is weighted by the number of negatives per positive in the network's
  training part, 7153 / 501 = 14.277. A cancelled order then counts about as much in the loss
  as 14 completed orders, which counters the imbalance (6.5 percent positives) without
  resampling the data. The side effect is that the predicted probabilities are inflated compared with the true
  cancellation rate, so a decision threshold has to be chosen on held-out predictions (task 21).
- **Optimiser:** `torch.optim.Adam` with an initial learning rate of 0.001.
- **Hand check:** for the first 256 training orders the loss is
  -mean( weight x y x log(p) + (1 - y) x log(1 - p) ). The library gives 1.629581 and the formula gives
  1.629581; the script asserts that they agree to within 1e-5.

## Task 19: Training loop

- **Validation split:** 20 percent of the training set, stratified on `cancelled`, seed 42: 7654 orders
  (501 cancelled) for training the network and 1914 orders (125 cancelled) for
  validation. The test set is not used in this stage until task 21, and never to choose anything.
- **DataLoader:** mini-batches of 256 with shuffling on (a seeded generator), over the training part only.
- **Five steps per batch, in this order:** `optimizer.zero_grad()`, the forward pass `model(xb)`, the loss
  `criterion(logits, yb)`, the backward pass `loss.backward()` and the optimiser step `optimizer.step()`.
- **Evaluation:** `model.eval()` (batch normalisation uses its running statistics) inside `torch.no_grad()`, so no
  gradients are tracked. The metric is the precision-recall AUC of the validation orders.

## Task 20: Scheduler, early stopping and checkpoint

- **Scheduler:** `ReduceLROnPlateau` on the validation PR-AUC (mode max, factor 0.5, patience 3): the learning rate
  is halved when the validation PR-AUC has not improved for 4 epochs. It started at 0.001 and ended at
  0.00025.
- **Early stopping:** on the validation PR-AUC with patience 8 and a cap of 60 epochs. The
  scheduler's patience (3) is shorter than the early-stopping patience (8), so the learning rate is lowered before
  training is abandoned.
- **Result:** early stopping after 8 epochs without improvement of the validation PR-AUC. The network ran 21 epochs; the best epoch was 13 with a validation
  PR-AUC of 0.2775. This best value is slightly optimistic, because it is the maximum over the epochs of the
  same validation set that selected it.

| Epoch | Training loss | Validation loss | Validation PR-AUC | Learning rate | Note |
|---|---|---|---|---|---|
| 1 | 1.3684 | 1.1598 | 0.1744 | 0.001 | best so far, weights saved |
| 2 | 1.1848 | 1.0909 | 0.2240 | 0.001 | best so far, weights saved |
| 3 | 1.1185 | 1.0746 | 0.2437 | 0.001 | best so far, weights saved |
| 4 | 1.0812 | 1.0610 | 0.2617 | 0.001 | best so far, weights saved |
| 5 | 1.0489 | 1.0619 | 0.2677 | 0.001 | best so far, weights saved |
| 6 | 1.0220 | 1.0623 | 0.2722 | 0.001 | best so far, weights saved |
| 7 | 1.0037 | 1.0617 | 0.2721 | 0.001 |  |
| 8 | 0.9849 | 1.0688 | 0.2727 | 0.001 | best so far, weights saved |
| 9 | 0.9696 | 1.0707 | 0.2765 | 0.001 | best so far, weights saved |
| 10 | 0.9548 | 1.0810 | 0.2735 | 0.001 |  |
| 11 | 0.9467 | 1.0806 | 0.2747 | 0.001 |  |
| 12 | 0.9327 | 1.0951 | 0.2727 | 0.001 |  |
| 13 | 0.9121 | 1.0925 | 0.2775 | 0.001 | best so far, weights saved |
| 14 | 0.9067 | 1.1113 | 0.2693 | 0.001 |  |
| 15 | 0.8939 | 1.1041 | 0.2741 | 0.001 |  |
| 16 | 0.8861 | 1.1037 | 0.2660 | 0.001 |  |
| 17 | 0.8688 | 1.1210 | 0.2695 | 0.001 | learning rate reduced to 0.0005 |
| 18 | 0.8544 | 1.1219 | 0.2685 | 0.0005 |  |
| 19 | 0.8462 | 1.1280 | 0.2740 | 0.0005 |  |
| 20 | 0.8394 | 1.1346 | 0.2684 | 0.0005 |  |
| 21 | 0.8342 | 1.1412 | 0.2653 | 0.0005 | learning rate reduced to 0.00025; early stopping |

The learning rate column shows the rate used during each epoch; a note in the last column says when the scheduler
lowered it for the following epochs.

- **Checkpoint:** the best weights were saved with `torch.save(model.state_dict(), "models/cancel_mlp.pt")`. The file
  was loaded into a freshly constructed `CancelMLP` and its logits on the validation set were compared with those of
  the best-epoch model: the largest absolute difference is 0.00e+00, and the script asserts that it is below
  1e-6.

## Task 21: Comparison with the Stage 2 model (test set)

Both models were evaluated once on the test set (2392 orders, 157 cancelled) with the same
cost rule: a missed cancellation costs INR 120 and an unnecessary confirmation call costs INR 15. No threshold was
chosen on the test set.

- **Stage 2 model:** the saved logistic regression pipeline with the saved threshold 0.12, which was chosen by
  lowest expected cost on training out-of-fold probabilities (9,568 orders).
- **Neural network:** the best-epoch weights with a threshold of 0.67, chosen by lowest expected cost on the
  validation predictions (1914 orders, 125 cancelled; sweep 0.05 to 0.95 in steps of 0.01, ties to the
  lowest threshold). Its threshold is much higher than 0.12 because the positive-class weight inflates its
  probabilities.

| Model | Threshold | PR-AUC | Recall | Precision | Cost (INR per 1,000 orders) | Orders flagged | TN / FP / FN / TP |
|---|---|---|---|---|---|---|---|
| Logistic regression (Stage 2) | 0.12 | 0.3272 | 0.5414 | 0.2478 | 5230 | 343 | 1977 / 258 / 72 / 85 |
| Neural network (Stage 3) | 0.67 | 0.3214 | 0.5159 | 0.2523 | 5318 | 321 | 1995 / 240 / 76 / 81 |

For reference, flagging nobody costs 7876 and flagging every order costs 14015 INR per
1,000 orders on this test set. The logistic regression row repeats the Stage 2 result.

**How to read the comparison.** The network was trained on 80 percent of the training set (7654 orders) and its
threshold comes from a smaller validation set, while the logistic regression used all 9568 training orders, so
the network's threshold is the noisier of the two. The test set holds only 157 cancellations, so small
differences in precision, recall or cost are not reliable. The decision rule was fixed before the comparison: a cost
difference below 5% counts as noise, and in a tie the simpler, more interpretable model is preferred. The
cost difference is -1.7% (positive means the network is cheaper).

**Recommendation (93 words).** Serve the logistic regression. Accuracy: the two are practically tied: PR-AUC 0.327 against 0.321 and cost 5230 against 5318 INR per 1,000 orders, a difference of 1.7% that is within the noise of 157 test cancellations. Interpretability: the logistic regression's coefficients can be read directly, while the network needs a post-hoc explainer such as SHAP. Operating cost: its file is 0.003 MB and needs only scikit-learn, while the network needs the PyTorch runtime and a threshold fitted on only 1914 validation orders; it flags 343 of 2392 orders against 321 for the network.
