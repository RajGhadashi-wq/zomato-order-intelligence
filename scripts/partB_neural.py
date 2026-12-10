
# ---------------- Task 17: Define neural network ----------------

import torch
import torch.nn as nn

# Input feature count from Stage 2 preprocessing
input_features = X_train_processed.shape[1]

print("Input features:", input_features)


# 1. Define neural network using nn.Module
class CancellationMLP(nn.Module):

    def __init__(self, input_dim):
        super().__init__()

        self.network = nn.Sequential(

            # First hidden layer: 64 neurons
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),

            # Second hidden layer: 32 neurons
            nn.Linear(64, 32),
            nn.BatchNorm1d(32),
            nn.ReLU(),

            # Output layer: 1 neuron
            nn.Linear(32, 1)
        )

        # He (Kaiming) initialisation
        for layer in self.modules():

            if isinstance(layer, nn.Linear):

                nn.init.kaiming_normal_(
                    layer.weight,
                    mode="fan_in",
                    nonlinearity="relu"
                )

                nn.init.zeros_(layer.bias)

    def forward(self, x):
        return self.network(x)


# 2. Create model
model = CancellationMLP(input_features)

print("\nNeural Network Architecture:")
print(model)


# 3. Parameter count - Method 1 (Manual calculation)

manual_parameters = (
    (input_features * 64 + 64)  # First Linear layer
    + (64 * 2)                  # First BatchNorm
    + (64 * 32 + 32)            # Second Linear layer
    + (32 * 2)                  # Second BatchNorm
    + (32 * 1 + 1)              # Output Linear layer
)


# 4. Parameter count - Method 2 (PyTorch)

pytorch_parameters = sum(
    p.numel() for p in model.parameters()
)


# 5. Print parameter counts
print("\nParameter Count:")
print("Manual calculation:", manual_parameters)
print("PyTorch calculation:", pytorch_parameters)


# 6. Assert both parameter counts are equal
assert manual_parameters == pytorch_parameters, (
    "Parameter count mismatch!"
)

print("\nTask 17 completed successfully!")
