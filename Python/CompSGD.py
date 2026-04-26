# Program 5: Comparison of SGD and Mini-Batch Gradient Descent

# Import required libraries
import numpy as np
import matplotlib.pyplot as plt
import time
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

# Function to create ANN model
def create_model():
    model = Sequential()
    model.add(Dense(8, input_dim=10, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))

    model.compile(optimizer='adam',
                  loss='binary_crossentropy',
                  metrics=['accuracy'])
    return model

# -------------------------------
# SGD (batch_size = 1)
# -------------------------------
print("Training using Stochastic Gradient Descent (SGD)")

model_sgd = create_model()

start_time = time.time()

history_sgd = model_sgd.fit(X_train, y_train,
                            epochs=30,
                            batch_size=1,
                            validation_data=(X_test, y_test),
                            verbose=0)

sgd_time = time.time() - start_time

loss_sgd, acc_sgd = model_sgd.evaluate(X_test, y_test, verbose=0)

# -------------------------------
# Mini-Batch GD (batch_size = 32)
# -------------------------------
print("\nTraining using Mini-Batch Gradient Descent")

model_mbgd = create_model()

start_time = time.time()

history_mbgd = model_mbgd.fit(X_train, y_train,
                              epochs=30,
                              batch_size=32,
                              validation_data=(X_test, y_test),
                              verbose=0)

mbgd_time = time.time() - start_time

loss_mbgd, acc_mbgd = model_mbgd.evaluate(X_test, y_test, verbose=0)

# -------------------------------
# Results
# -------------------------------
print("\nPerformance Comparison")
print("------------------------------------------")
print(f"SGD Accuracy: {acc_sgd:.4f}")
print(f"SGD Training Time: {sgd_time:.2f} seconds")

print(f"\nMini-Batch GD Accuracy: {acc_mbgd:.4f}")
print(f"Mini-Batch GD Training Time: {mbgd_time:.2f} seconds")

# Plot validation loss comparison
plt.figure(figsize=(10, 6))

plt.plot(history_sgd.history['val_loss'], label='SGD')
plt.plot(history_mbgd.history['val_loss'], label='Mini-Batch GD')

plt.title("Validation Loss Comparison")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.grid(True)
plt.show()
