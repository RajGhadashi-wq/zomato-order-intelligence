import os
import json
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.model_selection import train_test_split

from src.features import build_features  # noqa: F401  (joblib needs it to load the saved pipeline)

torch.manual_seed(42)
np.random.seed(42)


from sklearn.metrics import confusion_matrix, roc_auc_score, average_precision_score

from torch.utils.data import DataLoader, TensorDataset


TARGET = "cancelled"
train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")

# Stage 2 preprocessing, already fitted on the training set (no labels used):
# build_features, imputation, scaling and one-hot encoding. We drop the model step and keep the rest.
cancel_pipe = joblib.load("models/cancel_pipeline.joblib")
pre = cancel_pipe[:-1]
X_all = np.asarray(pre.transform(train.drop(columns=[TARGET])), dtype=np.float32)
X_test = np.asarray(pre.transform(test.drop(columns=[TARGET])), dtype=np.float32)
y_all = train[TARGET].to_numpy(dtype=np.float32)
y_test = test[TARGET].to_numpy(dtype=np.float32)
assert not np.isnan(X_all).any() and not np.isnan(X_test).any()
n_features = X_all.shape[1]
print(f"train rows {len(train)} | test rows {len(test)} | features after preprocessing {n_features}")

# validation split: 20 percent of the training set, stratified, seed 42 (used again in tasks 19 and 20)
tr_idx, va_idx = train_test_split(np.arange(len(train)), test_size=0.2, stratify=y_all, random_state=42)
X_tr, y_tr = X_all[tr_idx], y_all[tr_idx]
X_va, y_va = X_all[va_idx], y_all[va_idx]
print(f"network training part: {len(X_tr)} orders ({int(y_tr.sum())} cancelled) | "
      f"validation part: {len(X_va)} orders ({int(y_va.sum())} cancelled)")
report = []

# ---------------- Task 17: model definition ----------------
class CancelMLP(nn.Module):
    """Input -> Linear 64 -> BatchNorm -> ReLU -> Linear 32 -> BatchNorm -> ReLU -> Linear 1 (raw logit)."""

    def __init__(self, n_in):
        super().__init__()
        self.fc1 = nn.Linear(n_in, 64)
        self.bn1 = nn.BatchNorm1d(64)
        self.fc2 = nn.Linear(64, 32)
        self.bn2 = nn.BatchNorm1d(32)
        self.out = nn.Linear(32, 1)
        self.act = nn.ReLU()
        for layer in (self.fc1, self.fc2, self.out):          # He (Kaiming) initialisation of every linear layer
            nn.init.kaiming_normal_(layer.weight, mode="fan_in", nonlinearity="relu")
            nn.init.zeros_(layer.bias)

    def forward(self, x):
        x = self.act(self.bn1(self.fc1(x)))                   # batch normalisation BEFORE the ReLU
        x = self.act(self.bn2(self.fc2(x)))
        return self.out(x).squeeze(1)                         # output layer: no batch norm, no ReLU


model = CancelMLP(n_features)
print(model)

# parameter count two ways
sizes = [n_features, 64, 32, 1]
linear_params = sum(i * o + o for i, o in zip(sizes[:-1], sizes[1:]))     # inputs x outputs + biases
bn_params = 2 * 64 + 2 * 32                                               # scale and shift per unit
formula_total = linear_params + bn_params
library_total = sum(p.numel() for p in model.parameters())
print(f"parameters by formula: linear {linear_params} + batch norm {bn_params} = {formula_total}")
print(f"parameters by sum(p.numel()): {library_total}")
assert formula_total == library_total, "the two parameter counts differ"

# check the He initialisation: weight standard deviation should be close to sqrt(2 / fan_in); biases start at zero
ratios = {}
for name, layer, fan_in in [("fc1", model.fc1, n_features), ("fc2", model.fc2, 64)]:
    ratios[name] = float(layer.weight.std()) / float(np.sqrt(2.0 / fan_in))
    assert 0.9 < ratios[name] < 1.1, f"{name} weights do not look He-initialised"
assert all(float(l.bias.abs().sum()) == 0.0 for l in (model.fc1, model.fc2, model.out))
print(f"He initialisation check (std / sqrt(2/fan_in)): fc1 {ratios['fc1']:.3f}, fc2 {ratios['fc2']:.3f}")

p_fc1, p_fc2, p_out = n_features * 64 + 64, 64 * 32 + 32, 32 * 1 + 1
report.append(f"""# Part B, Stage 3: neural-network challenger (PyTorch)

The network predicts the same event as Stage 2 (`cancelled` = 1) from the same inputs. It reuses the fitted
preprocessing of the saved Stage 2 pipeline (`models/cancel_pipeline.joblib`: `build_features`, imputation, scaling,
one-hot encoding with `drop="first"`), converted to dense float32 arrays, so both models see identical features
({n_features} columns). That preprocessing was fitted on the training set only and uses no labels. All random seeds
are 42.

## Task 17: Model definition

`CancelMLP` subclasses `nn.Module`. Each hidden linear layer is followed by batch normalisation and then a ReLU;
the output layer has neither. All three linear layers use He (Kaiming) normal initialisation with zero biases,
because a ReLU zeroes about half of its inputs, and a weight variance of 2 / fan-in keeps the size of the signal
stable from layer to layer.

| Layer | Shape | Parameters |
|---|---|---|
| Linear 1 | {n_features} to 64 | {p_fc1} |
| BatchNorm 1 | 64 | 128 |
| ReLU | 64 | 0 |
| Linear 2 | 64 to 32 | {p_fc2} |
| BatchNorm 2 | 32 | 64 |
| ReLU | 32 | 0 |
| Linear 3 (output, raw logit) | 32 to 1 | {p_out} |

**Parameter count, two ways.** By formula, the linear layers have {linear_params} parameters (inputs times outputs
plus biases, summed) and the two batch-norm layers have {bn_params} (a scale and a shift per unit; their running
mean and variance are buffers, not trained parameters), a total of {formula_total}. The sum of
`p.numel()` over `model.parameters()` is {library_total}. The script asserts that the two are equal.

**He initialisation check.** The standard deviation of the first-layer weights is {ratios['fc1']:.3f} times
sqrt(2 / {n_features}) and that of the second layer is {ratios['fc2']:.3f} times sqrt(2 / 64), both close to 1,
and all biases start at zero.
""")

# ---------------- Task 18: loss and optimiser ----------------
n_neg, n_pos = int((y_tr == 0).sum()), int((y_tr == 1).sum())
pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32)        # negatives per positive, training part
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)                # sigmoid + binary cross-entropy in one stable step
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
print(f"positive class weight (negatives per positive, training part): {float(pos_weight):.3f}")

# hand check of the weighted loss on the first 256 training orders
xb, yb = torch.from_numpy(X_tr[:256]), torch.from_numpy(y_tr[:256])
model.eval()
with torch.no_grad():
    z = model(xb)
    lib_loss = float(criterion(z, yb))
    p = torch.sigmoid(z.double())
    y64 = yb.double()
    manual = float(-(pos_weight.double() * y64 * torch.log(p) + (1 - y64) * torch.log(1 - p)).mean())
assert abs(lib_loss - manual) < 1e-5, "weighted loss differs from the hand formula"
print(f"weighted BCE on a batch of 256: library {lib_loss:.6f} | by hand {manual:.6f} (equal within 1e-5)")

report.append(f"""## Task 18: Loss and optimiser

- **Loss:** `nn.BCEWithLogitsLoss(pos_weight=...)`, the combined logits version of a sigmoid output with binary
  cross-entropy, which is more stable numerically than a separate sigmoid followed by `BCELoss`. The network
  therefore outputs raw logits and the probability is `sigmoid(logit)`.
- **Class weighting:** the positive class is weighted by the number of negatives per positive in the network's
  training part, {n_neg} / {n_pos} = {float(pos_weight):.3f}. A cancelled order then counts about as much in the loss
  as {float(pos_weight):.0f} completed orders, which counters the imbalance (6.5 percent positives) without
  resampling the data. The side effect is that the predicted probabilities are inflated compared with the true
  cancellation rate, so a decision threshold has to be chosen on held-out predictions (task 21).
- **Optimiser:** `torch.optim.Adam` with an initial learning rate of 0.001.
- **Hand check:** for the first 256 training orders the loss is
  -mean( weight x y x log(p) + (1 - y) x log(1 - p) ). The library gives {lib_loss:.6f} and the formula gives
  {manual:.6f}; the script asserts that they agree to within 1e-5.
""")
# ---------------- Tasks 19 and 20: training loop, scheduler, early stopping, checkpoint ----------------

BATCH, MAX_EPOCHS, PATIENCE = 256, 60, 8
CKPT = "models/cancel_mlp.pt"
os.makedirs("models", exist_ok=True)

# a fresh network and optimiser for training (the objects of task 18 were only used for the checks)
torch.manual_seed(42)
model = CancelMLP(n_features)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)
loader = DataLoader(TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr)),
                    batch_size=BATCH, shuffle=True, generator=torch.Generator().manual_seed(42))
xv, yv = torch.from_numpy(X_va), torch.from_numpy(y_va)

history, best_ap, best_epoch, bad_epochs, best_state, stop_reason = [], -1.0, 0, 0, None, ""
for epoch in range(1, MAX_EPOCHS + 1):
    lr_now = optimizer.param_groups[0]["lr"]
    model.train()
    running, seen = 0.0, 0
    for xb, yb in loader:
        optimizer.zero_grad()                  # 1. zero the gradients
        logits = model(xb)                     # 2. forward pass
        loss = criterion(logits, yb)           # 3. loss
        loss.backward()                        # 4. backward pass
        optimizer.step()                       # 5. optimiser step
        running += loss.item() * len(xb)
        seen += len(xb)
    train_loss = running / seen

    model.eval()
    with torch.no_grad():                      # evaluation without gradient tracking
        val_logits = model(xv)
        val_loss = float(criterion(val_logits, yv))
        val_ap = float(average_precision_score(y_va, torch.sigmoid(val_logits).numpy()))
    scheduler.step(val_ap)

    notes = []
    if val_ap > best_ap:
        best_ap, best_epoch, bad_epochs = val_ap, epoch, 0
        best_state = {k: v.clone() for k, v in model.state_dict().items()}
        torch.save(model.state_dict(), CKPT)
        notes.append("best so far, weights saved")
    else:
        bad_epochs += 1
    new_lr = optimizer.param_groups[0]["lr"]
    if new_lr < lr_now:
        notes.append(f"learning rate reduced to {new_lr:.6g}")
    stop = bad_epochs >= PATIENCE
    if stop:
        notes.append("early stopping")
        stop_reason = f"early stopping after {PATIENCE} epochs without improvement of the validation PR-AUC"
    history.append((epoch, train_loss, val_loss, val_ap, lr_now, "; ".join(notes)))
    print(f"epoch {epoch:02d} | train loss {train_loss:.4f} | val loss {val_loss:.4f} | "
          f"val PR-AUC {val_ap:.4f} | lr {lr_now:.6g}" + (f" | {notes[-1]}" if notes else ""))
    if stop:
        break
if not stop_reason:
    stop_reason = f"reached the cap of {MAX_EPOCHS} epochs"
epochs_run = len(history)
print(f"training ended: {stop_reason} | epochs run {epochs_run} | best epoch {best_epoch} | best validation PR-AUC {best_ap:.4f}")


def predict_logits(m, X):
    m.eval()
    with torch.no_grad():
        return m(torch.from_numpy(X)).numpy()


# the model in memory is the LAST epoch; restore the best epoch, then check the saved file reloads exactly
model.load_state_dict(best_state)
logits_best = predict_logits(model, X_va)
fresh = CancelMLP(n_features)
fresh.load_state_dict(torch.load(CKPT, map_location="cpu", weights_only=True))
logits_fresh = predict_logits(fresh, X_va)
max_diff = float(np.abs(logits_best - logits_fresh).max())
assert max_diff < 1e-6, f"reloaded weights differ from the best weights (max difference {max_diff})"
print(f"checkpoint {CKPT} reloaded into a fresh model | max logit difference on the validation set {max_diff:.2e} (below 1e-6)")

hist_md = ("| Epoch | Training loss | Validation loss | Validation PR-AUC | Learning rate | Note |\n"
           "|---|---|---|---|---|---|\n" + "\n".join(
               f"| {e} | {tl:.4f} | {vl:.4f} | {ap:.4f} | {lr:.6g} | {n} |" for e, tl, vl, ap, lr, n in history))
lr_changes = [(e, lr) for e, _, _, _, lr, _ in history]
lr_start, lr_end = history[0][4], optimizer.param_groups[0]["lr"]

report.append(f"""## Task 19: Training loop

- **Validation split:** 20 percent of the training set, stratified on `cancelled`, seed 42: {len(X_tr)} orders
  ({int(y_tr.sum())} cancelled) for training the network and {len(X_va)} orders ({int(y_va.sum())} cancelled) for
  validation. The test set is not used in this stage until task 21, and never to choose anything.
- **DataLoader:** mini-batches of {BATCH} with shuffling on (a seeded generator), over the training part only.
- **Five steps per batch, in this order:** `optimizer.zero_grad()`, the forward pass `model(xb)`, the loss
  `criterion(logits, yb)`, the backward pass `loss.backward()` and the optimiser step `optimizer.step()`.
- **Evaluation:** `model.eval()` (batch normalisation uses its running statistics) inside `torch.no_grad()`, so no
  gradients are tracked. The metric is the precision-recall AUC of the validation orders.

## Task 20: Scheduler, early stopping and checkpoint

- **Scheduler:** `ReduceLROnPlateau` on the validation PR-AUC (mode max, factor 0.5, patience 3): the learning rate
  is halved when the validation PR-AUC has not improved for 4 epochs. It started at {lr_start:g} and ended at
  {lr_end:g}.
- **Early stopping:** on the validation PR-AUC with patience {PATIENCE} and a cap of {MAX_EPOCHS} epochs. The
  scheduler's patience (3) is shorter than the early-stopping patience (8), so the learning rate is lowered before
  training is abandoned.
- **Result:** {stop_reason}. The network ran {epochs_run} epochs; the best epoch was {best_epoch} with a validation
  PR-AUC of {best_ap:.4f}. This best value is slightly optimistic, because it is the maximum over the epochs of the
  same validation set that selected it.

{hist_md}

The learning rate column shows the rate used during each epoch; a note in the last column says when the scheduler
lowered it for the following epochs.

- **Checkpoint:** the best weights were saved with `torch.save(model.state_dict(), "models/cancel_mlp.pt")`. The file
  was loaded into a freshly constructed `CancelMLP` and its logits on the validation set were compared with those of
  the best-epoch model: the largest absolute difference is {max_diff:.2e}, and the script asserts that it is below
  1e-6.
""")

# ---------------- Task 21: comparison with the Stage 2 model on the test set ----------------


COST_FN, COST_FP = 120.0, 15.0        # INR: missed cancellation, unnecessary confirmation call
MARGIN = 0.05                          # cost differences below 5 percent are treated as noise


def cost_per_1000(y_true, proba, threshold):
    y = np.asarray(y_true).astype(int)
    pred = (np.asarray(proba) >= threshold).astype(int)
    tn, fp, fn, tp = (int(v) for v in confusion_matrix(y, pred, labels=[0, 1]).ravel())
    return 1000.0 * (COST_FN * fn + COST_FP * fp) / len(y), (tn, fp, fn, tp)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=np.float64)))


# network threshold: lowest expected cost on the VALIDATION predictions of the best epoch (never the test set)
p_val = sigmoid(logits_best)
thresholds = np.round(np.arange(0.05, 0.9501, 0.01), 2)
sweep = [(float(t), cost_per_1000(y_va, p_val, t)[0]) for t in thresholds]
nn_thr, nn_val_cost = min(sweep, key=lambda r: r[1])           # ties: the lowest threshold wins
print(f"network threshold chosen on validation predictions: {nn_thr:.2f} (validation cost {nn_val_cost:.0f} INR per 1,000 orders)")

# Stage 2 model: the saved pipeline and the saved threshold (chosen on training out-of-fold probabilities)
with open("models/cancel_threshold.json", encoding="utf-8") as f:
    lr_thr = float(json.load(f)["threshold"])
p_lr = cancel_pipe.predict_proba(test.drop(columns=[TARGET]))[:, 1]
p_nn = sigmoid(predict_logits(model, X_test))                   # `model` holds the best-epoch weights


def summarise(name, proba, thr):
    cost, (tn, fp, fn, tp) = cost_per_1000(y_test, proba, thr)
    return dict(name=name, thr=thr, ap=float(average_precision_score(y_test, proba)),
                roc=float(roc_auc_score(y_test, proba)), recall=tp / (tp + fn),
                precision=(tp / (tp + fp) if (tp + fp) else 0.0), cost=cost, flagged=tp + fp, cm=(tn, fp, fn, tp))


lr_s = summarise("Logistic regression (Stage 2)", p_lr, lr_thr)
nn_s = summarise("Neural network (Stage 3)", p_nn, nn_thr)
for s in (lr_s, nn_s):
    print(f"{s['name']}: threshold {s['thr']:.2f} | PR-AUC {s['ap']:.4f} | ROC-AUC {s['roc']:.4f} | "
          f"recall {s['recall']:.4f} | precision {s['precision']:.4f} | cost {s['cost']:.0f} | "
          f"flagged {s['flagged']} | TN/FP/FN/TP {s['cm']}")
nothing_cost = cost_per_1000(y_test, p_lr, 1.01)[0]
flag_all_cost = cost_per_1000(y_test, p_lr, 0.0)[0]

# recommendation by a rule fixed in advance
rel = (lr_s["cost"] - nn_s["cost"]) / lr_s["cost"]              # positive: the network is cheaper
lr_mb = os.path.getsize("models/cancel_pipeline.joblib") / (1024 * 1024)
nn_mb = os.path.getsize("models/cancel_mlp.pt") / (1024 * 1024)
if rel > MARGIN:
    verdict, winner = "Serve the neural network.", "network"
    acc = (f"it is cheaper, {nn_s['cost']:.0f} against {lr_s['cost']:.0f} INR per 1,000 orders ({rel:.1%} lower), "
           f"with PR-AUC {nn_s['ap']:.3f} against {lr_s['ap']:.3f}.")
elif rel < -MARGIN:
    verdict, winner = "Serve the logistic regression.", "logistic regression"
    acc = (f"it is cheaper, {lr_s['cost']:.0f} against {nn_s['cost']:.0f} INR per 1,000 orders ({-rel:.1%} lower), "
           f"with PR-AUC {lr_s['ap']:.3f} against {nn_s['ap']:.3f}.")
else:
    verdict, winner = "Serve the logistic regression.", "logistic regression"
    acc = (f"the two are practically tied: PR-AUC {lr_s['ap']:.3f} against {nn_s['ap']:.3f} and cost "
           f"{lr_s['cost']:.0f} against {nn_s['cost']:.0f} INR per 1,000 orders, a difference of {abs(rel):.1%} "
           f"that is within the noise of {int(y_test.sum())} test cancellations.")
if winner == "network":
    interp = "the network needs a post-hoc explainer such as SHAP to explain one order, which is the price of its gain."
    ops = (f"serving it adds the PyTorch runtime and a threshold fitted on only {len(y_va)} validation orders; "
           f"it flags {nn_s['flagged']} of {len(y_test)} orders against {lr_s['flagged']} for the logistic regression.")
else:
    interp = "the logistic regression's coefficients can be read directly, while the network needs a post-hoc explainer such as SHAP."
    ops = (f"its file is {lr_mb:.3f} MB and needs only scikit-learn, while the network needs the PyTorch runtime and a "
           f"threshold fitted on only {len(y_va)} validation orders; it flags {lr_s['flagged']} of {len(y_test)} orders "
           f"against {nn_s['flagged']} for the network.")
recommendation = f"{verdict} Accuracy: {acc} Interpretability: {interp} Operating cost: {ops}"
n_words = len(recommendation.split())
assert n_words <= 150, f"recommendation has {n_words} words"
print(f"cost difference (positive = network cheaper): {rel:.1%} | decision: {winner} | recommendation words: {n_words}")
print(recommendation)


def row(s):
    tn, fp, fn, tp = s["cm"]
    return (f"| {s['name']} | {s['thr']:.2f} | {s['ap']:.4f} | {s['recall']:.4f} | {s['precision']:.4f} | "
            f"{s['cost']:.0f} | {s['flagged']} | {tn} / {fp} / {fn} / {tp} |")


cmp_md = ("| Model | Threshold | PR-AUC | Recall | Precision | Cost (INR per 1,000 orders) | Orders flagged | TN / FP / FN / TP |\n"
          "|---|---|---|---|---|---|---|---|\n" + row(lr_s) + "\n" + row(nn_s))

report.append(f"""## Task 21: Comparison with the Stage 2 model (test set)

Both models were evaluated once on the test set ({len(y_test)} orders, {int(y_test.sum())} cancelled) with the same
cost rule: a missed cancellation costs INR 120 and an unnecessary confirmation call costs INR 15. No threshold was
chosen on the test set.

- **Stage 2 model:** the saved logistic regression pipeline with the saved threshold {lr_thr:.2f}, which was chosen by
  lowest expected cost on training out-of-fold probabilities (9,568 orders).
- **Neural network:** the best-epoch weights with a threshold of {nn_thr:.2f}, chosen by lowest expected cost on the
  validation predictions ({len(y_va)} orders, {int(y_va.sum())} cancelled; sweep 0.05 to 0.95 in steps of 0.01, ties to the
  lowest threshold). Its threshold is much higher than 0.12 because the positive-class weight inflates its
  probabilities.

{cmp_md}

For reference, flagging nobody costs {nothing_cost:.0f} and flagging every order costs {flag_all_cost:.0f} INR per
1,000 orders on this test set. The logistic regression row repeats the Stage 2 result.

**How to read the comparison.** The network was trained on 80 percent of the training set ({len(X_tr)} orders) and its
threshold comes from a smaller validation set, while the logistic regression used all {len(train)} training orders, so
the network's threshold is the noisier of the two. The test set holds only {int(y_test.sum())} cancellations, so small
differences in precision, recall or cost are not reliable. The decision rule was fixed before the comparison: a cost
difference below {MARGIN:.0%} counts as noise, and in a tie the simpler, more interpretable model is preferred. The
cost difference is {rel:.1%} (positive means the network is cheaper).

**Recommendation ({n_words} words).** {recommendation}
""")

# --- write report (keep this block at the bottom) ---
os.makedirs("reports", exist_ok=True)
with open("reports/partB_neural_challenger.md", "w", encoding="utf-8") as f:
    f.write("\n".join(report))
print("Report updated.")