# Self-Pruning Neural Network on CIFAR-10

## Objective
To build a neural network that automatically removes unnecessary weights during training using adaptive pruning techniques.

## Dataset
CIFAR-10 image dataset containing 10 classes:
- Airplane
- Automobile
- Bird
- Cat
- Deer
- Dog
- Frog
- Horse
- Ship
- Truck

## Features
- Adaptive lambda pruning
- Layer-wise pruning visualization
- Gate distribution visualization
- Confusion matrix
- Best model saving
- Early stopping
- Normal neural network vs self-pruning neural network comparison

## Technologies Used
- Python
- PyTorch
- Matplotlib
- NumPy
- Scikit-learn

## Model Architecture
The project uses a fully connected neural network with:
- Input Layer: 3072 neurons
- Hidden Layer 1: 512 neurons
- Hidden Layer 2: 256 neurons
- Output Layer: 10 neurons

The self-pruning model uses learnable gate values to remove unnecessary weights during training.

## Results

| Metric | Value |
|--------|--------|
| Normal Model Accuracy | 52.89% |
| Self-Pruning Model Accuracy | 56.56% |
| FC1 Pruning | 93.97% |
| FC2 Pruning | 87.60% |
| FC3 Pruning | 45.39% |

## Novelty
- Adaptive lambda gradually increases pruning pressure during training
- Self-pruning model automatically removes unnecessary weights
- Comparison with a normal neural network
- Visualization of pruning percentage for each layer
- Confusion matrix analysis for CIFAR-10 classes
- Better accuracy achieved with fewer active parameters

## Output Files
- best_model.pth
- pruning_per_layer.png
- gate_distribution.png
- confusion_matrix.png
- model_comparison.png

## Project Structure

```text
Self-Pruning-Neural-Network/
│
├── data/
├── best_model.pth
├── main.py
├── pruning_per_layer.png
├── gate_distribution.png
├── confusion_matrix.png
├── model_comparison.png
├── requirements.txt
└── README.md