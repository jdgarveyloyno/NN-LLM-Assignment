import time
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from torch.utils.data import TensorDataset, DataLoader

# Took this from 3.1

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

class FlexibleNeuralNetwork(nn.Module):
    def __init__(self, hidden_sizes):
        super().__init__()
        layers = []
        input_size = 2

        for hidden_size in hidden_sizes:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            input_size = hidden_size

        layers.append(nn.Linear(input_size, 1))
        layers.append(nn.Sigmoid())

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)
    
models = {
    "Model A": [4],
    "Model B": [16],
    "Model C": [16, 16],
    "Model D": [32, 32, 32]
}

def train_model(hidden_sizes):
    torch.manual_seed(42)
    model = FlexibleNeuralNetwork(hidden_sizes)

    dataloader = DataLoader(
        TensorDataset(X_train, y_train),
        batch_size=32,
        shuffle=True,
        generator=torch.Generator().manual_seed(42)
    )

    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

    history = []
    start = time.perf_counter()

    for epoch in range(100):
        model.train()
        total_loss = 0.0

        for batch_X, batch_y in dataloader:
            predictions = model(batch_X)
            error = criterion(predictions, batch_y)

            optimizer.zero_grad()
            error.backward()
            optimizer.step()

            total_loss += error.item()

        history.append(total_loss / len(dataloader))

    training_time = time.perf_counter() - start

    model.eval()
    with torch.no_grad():
        probabilities = model(X_test)
        predictions = (probabilities >= 0.5).float()
        accuracy = (predictions == y_test).float().mean().item()

    parameters = sum(p.numel() for p in model.parameters())

    return {
        "model": model,
        "parameters": parameters,
        "loss": history[-1],
        "accuracy": accuracy,
        "time": training_time,
        "history": history
    }

results = {}
for name, architecture in models.items():
    result = train_model(architecture)
    results[name] = result
    print(name)
    print("Parameters:", result["parameters"])
    print("Final Loss:", result["loss"])
    print("Accuracy:", result["accuracy"])
    print("Training Time:", result["time"])
    print("-" * 40)


for name, result in results.items():
    plt.plot(result["history"], label=name)

plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.title("Comparison of Neural Networks")
plt.legend()
plt.grid()
plt.show()