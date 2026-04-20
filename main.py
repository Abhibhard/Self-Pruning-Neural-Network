import torch
import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using Device:", device)

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

trainset = torchvision.datasets.CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=transform
)

testset = torchvision.datasets.CIFAR10(
    root='./data',
    train=False,
    download=True,
    transform=transform
)

trainloader = torch.utils.data.DataLoader(trainset, batch_size=64, shuffle=True)
testloader = torch.utils.data.DataLoader(testset, batch_size=64, shuffle=False)

class PrunableLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()

        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.01)
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.gate_scores = nn.Parameter(torch.randn(out_features, in_features))

    def forward(self, x):
        gates = torch.sigmoid(self.gate_scores)
        pruned_weights = self.weight * gates
        return torch.matmul(x, pruned_weights.t()) + self.bias

class SelfPruningNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.flatten = nn.Flatten()
        self.fc1 = PrunableLinear(32 * 32 * 3, 512)
        self.fc2 = PrunableLinear(512, 256)
        self.fc3 = PrunableLinear(256, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

class NormalNet(nn.Module):
    def __init__(self):
        super().__init__()

        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(32 * 32 * 3, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, 10)
        self.relu = nn.ReLU()

    def forward(self, x):
        x = self.flatten(x)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x

def sparsity_loss(model):
    loss = 0
    for module in model.modules():
        if isinstance(module, PrunableLinear):
            gates = torch.sigmoid(module.gate_scores)
            loss += gates.sum()
    return loss

model = SelfPruningNet().to(device)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 20
best_accuracy = 0

patience = 3
counter = 0

all_preds = []
all_labels = []

print("\nTraining Self-Pruning Model...\n")

for epoch in range(epochs):
    model.train()
    running_loss = 0

    lambda_value = 0.0001 * (1 + 0.1 * epoch)

    for images, labels in trainloader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        classification_loss = criterion(outputs, labels)
        sparse_loss = sparsity_loss(model)

        total_loss = classification_loss + lambda_value * sparse_loss

        total_loss.backward()
        optimizer.step()

        running_loss += total_loss.item()

    print(f"Epoch {epoch+1}/{epochs}, Loss: {running_loss:.4f}, Lambda: {lambda_value:.6f}")

    model.eval()
    correct = 0
    total = 0

    current_preds = []
    current_labels = []

    with torch.no_grad():
        for images, labels in testloader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            _, predicted = torch.max(outputs, 1)

            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            current_preds.extend(predicted.cpu().numpy())
            current_labels.extend(labels.cpu().numpy())

    accuracy = 100 * correct / total
    print(f"Accuracy: {accuracy:.2f}%")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        torch.save(model.state_dict(), "best_model.pth")
        print("Best model saved!\n")

        all_preds = current_preds
        all_labels = current_labels

        counter = 0
    else:
        counter += 1

    if counter >= patience:
        print("Early stopping triggered!\n")
        break

print(f"Best Self-Pruning Model Accuracy: {best_accuracy:.2f}%")

print("\nLayer-wise Pruning:")

layer_names = []
layer_pruning = []

for name, module in model.named_modules():
    if isinstance(module, PrunableLinear):
        gates = torch.sigmoid(module.gate_scores)
        pruned = (gates < 0.01).sum().item()
        total = gates.numel()

        pruning_percent = 100 * pruned / total

        print(f"{name}: {pruning_percent:.2f}% pruned")

        layer_names.append(name)
        layer_pruning.append(pruning_percent)

plt.figure(figsize=(8, 5))
plt.bar(layer_names, layer_pruning)
plt.xlabel("Layers")
plt.ylabel("Pruning Percentage")
plt.title("Layer-wise Pruning")
plt.savefig("pruning_per_layer.png")
plt.show()

all_gates = []

for module in model.modules():
    if isinstance(module, PrunableLinear):
        gates = torch.sigmoid(module.gate_scores).detach().cpu().numpy().flatten()
        all_gates.extend(gates)

plt.figure(figsize=(8, 5))
plt.hist(all_gates, bins=50)
plt.xlabel("Gate Value")
plt.ylabel("Frequency")
plt.title("Gate Value Distribution")
plt.savefig("gate_distribution.png")
plt.show()

class_names = trainset.classes

cm = confusion_matrix(all_labels, all_preds)

disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
fig, ax = plt.subplots(figsize=(10, 10))
disp.plot(ax=ax)
plt.title("Confusion Matrix")
plt.savefig("confusion_matrix.png")
plt.show()

print("\nTraining Normal Model for Comparison...\n")

normal_model = NormalNet().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(normal_model.parameters(), lr=0.001)

for epoch in range(5):
    normal_model.train()

    for images, labels in trainloader:
        images, labels = images.to(device), labels.to(device)

        optimizer.zero_grad()
        outputs = normal_model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

    print(f"Normal Model Epoch {epoch+1}/5 completed")

normal_model.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in testloader:
        images, labels = images.to(device), labels.to(device)

        outputs = normal_model(images)
        _, predicted = torch.max(outputs, 1)

        total += labels.size(0)
        correct += (predicted == labels).sum().item()

normal_accuracy = 100 * correct / total

print(f"\nNormal Model Accuracy: {normal_accuracy:.2f}%")
print(f"Self-Pruning Model Accuracy: {best_accuracy:.2f}%")

models = ['Normal Model', 'Self-Pruning Model']
accuracies = [normal_accuracy, best_accuracy]

plt.figure(figsize=(8, 5))
plt.bar(models, accuracies)
plt.ylabel("Accuracy")
plt.title("Model Accuracy Comparison")
plt.savefig("model_comparison.png")
plt.show()

print("\nFinal Results Summary")
print("----------------------")
print(f"Normal Model Accuracy: {normal_accuracy:.2f}%")
print(f"Self-Pruning Model Accuracy: {best_accuracy:.2f}%")

for name, pruning in zip(layer_names, layer_pruning):
    print(f"{name} Pruning: {pruning:.2f}%")