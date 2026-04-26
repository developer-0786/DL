
# Program 4: Batch Gradient Descent with Different Learning Rates

# Import required libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.preprocessing import StandardScaler

# Create dataset
X, y = make_classification(n_samples=1000,
                           n_features=2,
                           n_informative=2,
                           n_redundant=0,
                           n_classes=2,
                           random_state=42)

# Standardize dataset
scaler = StandardScaler()
X = scaler.fit_transform(X)

# Reshape target variable
y = y.reshape(-1, 1)

# Sigmoid activation function
def sigmoid(z):
    return 1 / (1 + np.exp(-z))

# Binary Cross-Entropy Loss
def compute_loss(y, y_pred):
    m = len(y)
    return -np.sum(y * np.log(y_pred + 1e-8) +
                   (1 - y) * np.log(1 - y_pred + 1e-8)) / m

# Batch Gradient Descent function
def batch_gradient_descent(X, y, learning_rate, epochs):
    m, n = X.shape

    # Initialize weights and bias
    W = np.zeros((n, 1))
    b = 0

    losses = []

    for i in range(epochs):
        # Forward propagation
        z = np.dot(X, W) + b
        y_pred = sigmoid(z)

        # Compute loss
        loss = compute_loss(y, y_pred)
        losses.append(loss)

        # Backward propagation
        dW = (1 / m) * np.dot(X.T, (y_pred - y))
        db = (1 / m) * np.sum(y_pred - y)

        # Update parameters
        W = W - learning_rate * dW
        b = b - learning_rate * db

    return losses

# Different learning rates
learning_rates = [0.001, 0.01, 0.1]

# Train model for each learning rate
plt.figure(figsize=(10, 6))

for lr in learning_rates:
    losses = batch_gradient_descent(X, y, lr, epochs=100)
    plt.plot(losses, label=f"LR = {lr}")

plt.title("Effect of Learning Rates on Convergence")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()