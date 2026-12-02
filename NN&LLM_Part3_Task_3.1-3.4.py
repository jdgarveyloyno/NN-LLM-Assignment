import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader
torch.manual_seed(42)
X = torch.randn(1000, 2)
y = (X[:, 0] * X[:, 1] > 0).float()
y = y.reshape(-1, 1)
X_train = X[:800]
y_train = y[:800]
X_test = X[800:]
y_test = y[800:]
dataset = TensorDataset(X_train, y_train)
dataloader = DataLoader(
 dataset,
 batch_size=32,
 shuffle=True
)

class NeuralNetwork(nn.Module):
    def __init__(self, hidden_size=16):
        super().__init__()
        self.network = nn.Sequential(
            # TODO: First linear layer
            nn.Linear(2, hidden_size),
            # TODO: Activation function
            nn.ReLU(),
            # TODO: Second linear layer
            nn.Linear(hidden_size, hidden_size),
            # TODO: Activation function
            nn.ReLU(),
            # TODO: Output layer
            nn.Linear(hidden_size, 1),
            # TODO: Output activation function
            nn.Sigmoid()
        )
    def forward(self, x):
        # TODO: Return the prediction
        return self.network(x)
        pass
model = NeuralNetwork()
print(model)

total = sum(p.numel() for p in model.parameters() if p.requires_grad)
print("Total parameters:", total)

criterion = nn.BCELoss()
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01
)

loss_history = []
epochs = 100

for epoch in range(epochs):
    model.train()
    total_loss = 0.0

    for batch_X, batch_y in dataloader:
        # 1. Forward propagation
        predictions = model(batch_X)

        # 2. Calculate the loss
        error = criterion(predictions, batch_y)

        # 3. Clear previous gradients
        optimizer.zero_grad()

        # 4. Backpropagation
        error.backward()

        # 5. Update model parameters
        optimizer.step()

        # 6. Accumulate batch loss
        total_loss += error.item()

    average_loss = total_loss / len(dataloader)
    loss_history.append(average_loss)

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch {epoch + 1}, "
            f"Loss: {average_loss:.4f}"
        )

# Plot training loss
plt.plot(range(1, epochs + 1), loss_history)
plt.xlabel("Epoch")
plt.ylabel("Training Loss")
plt.title("Neural Network Training")
plt.grid()
plt.show()


model.eval()

with torch.no_grad():
    probabilities = model(X_test)
    # TODO: Convert probabilities into classes
    predictions = (probabilities >= 0.5).float()
    # TODO: Calculate testing accuracy
    accuracy = (predictions == y_test).float().mean().item()
    # TODO: Display testing accuracy
    print(f"Testing Accuracy: {accuracy * 100:.2f}%")
        
    samples = torch.tensor([
            [2.0, 3.0],
            [-2.0, 3.0],
            [2.0, -3.0],
            [-2.0, -3.0]
        ])
    sample_probs = model(samples)
    sample_classes = (sample_probs >= 0.5).float()

    for i in range(len(samples)):
        x1, x2 = samples[i].tolist()
        prob = sample_probs[i].item()
        pred_cls = int(sample_classes[i].item())
        exp_cls = 1 if (x1 * x2 > 0) else 0
        print(f"({x1:>4}, {x2:>4}): Probability: {prob:.4f}, Predicted class: {pred_cls}, Expected class: {exp_cls}")
