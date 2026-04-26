# Program 2: Comparison of Sigmoid, Tanh, and ReLU Activation Functions

# Import required libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense

# Create binary classification dataset
X, y = make_classification(n_samples=1000,
                           n_features=10,
                           n_informative=8,
                           n_redundant=2,
                           n_classes=2,
                           random_state=42)

# Split dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Standardize dataset
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# List of activation functions
activations = ['sigmoid', 'tanh', 'relu']
history_dict = {}

# Train model for each activation function
for act in activations:
    print(f"\nTraining with {act.upper()} activation function")

    model = Sequential()
    model.add(Dense(8, input_dim=10, activation=act))
    model.add(Dense(1, activation='sigmoid'))

    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])

    history = model.fit(X_train, y_train,
                        epochs=30,
                        batch_size=16,
                        validation_data=(X_test, y_test),
                        verbose=0)

    history_dict[act] = history.history

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
    print(f"Test Accuracy using {act.upper()}: {accuracy:.4f}")

# Plot accuracy comparison
plt.figure(figsize=(10, 6))

for act in activations:
    plt.plot(history_dict[act]['val_accuracy'], label=act.upper())

plt.title("Validation Accuracy Comparison")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.grid(True)
plt.show()
