# Program 3: Comparison of MSE and Binary Cross-Entropy Loss Functions

# Import required libraries
import numpy as np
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

# Standardize the dataset
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# Function to build model
def create_model(loss_function):
    model = Sequential()
    model.add(Dense(8, input_dim=10, activation='relu'))
    model.add(Dense(1, activation='sigmoid'))

    model.compile(optimizer='adam',
                  loss=loss_function,
                  metrics=['accuracy'])
    return model

# Train using MSE Loss
print("Training using Mean Squared Error (MSE)")
model_mse = create_model('mean_squared_error')

history_mse = model_mse.fit(X_train, y_train,
                            epochs=30,
                            batch_size=16,
                            validation_data=(X_test, y_test),
                            verbose=0)

loss_mse, acc_mse = model_mse.evaluate(X_test, y_test, verbose=0)

# Train using Binary Cross-Entropy Loss
print("\nTraining using Binary Cross-Entropy")
model_bce = create_model('binary_crossentropy')

history_bce = model_bce.fit(X_train, y_train,
                            epochs=30,
                            batch_size=16,
                            validation_data=(X_test, y_test),
                            verbose=0)

loss_bce, acc_bce = model_bce.evaluate(X_test, y_test, verbose=0)

# Display results
print("\nPerformance Comparison")
print("----------------------------------")
print(f"MSE Loss Accuracy: {acc_mse:.4f}")
print(f"Binary Cross-Entropy Accuracy: {acc_bce:.4f}")
