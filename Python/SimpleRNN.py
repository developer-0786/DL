# Program 8: Simple RNN for Time-Series Prediction

# Import required libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense

# Generate sample time-series data (sine wave)
data = np.sin(np.arange(0, 100, 0.1))

# Normalize data
scaler = MinMaxScaler()
data = scaler.fit_transform(data.reshape(-1, 1))

# Create sequences
def create_sequences(data, seq_length):
    X, y = [], []

    for i in range(len(data) - seq_length):
        X.append(data[i:i + seq_length])
        y.append(data[i + seq_length])

    return np.array(X), np.array(y)

seq_length = 20
X, y = create_sequences(data, seq_length)

# Split dataset
train_size = int(len(X) * 0.8)

X_train = X[:train_size]
X_test = X[train_size:]

y_train = y[:train_size]
y_test = y[train_size:]

# Build Simple RNN model
model = Sequential()

model.add(SimpleRNN(50,
                    activation='tanh',
                    input_shape=(seq_length, 1)))

model.add(Dense(1))

# Compile model
model.compile(optimizer='adam',
              loss='mean_squared_error')

# Train model
model.fit(X_train, y_train,
          epochs=20,
          batch_size=32,
          verbose=1)

# Predict values
predictions = model.predict(X_test)

# Reverse normalization
predictions = scaler.inverse_transform(predictions)
y_test_actual = scaler.inverse_transform(y_test)

# Plot results
plt.figure(figsize=(10, 6))
plt.plot(y_test_actual, label='Actual Values')
plt.plot(predictions, label='Predicted Values')
plt.title("RNN Time-Series Prediction")
plt.xlabel("Time")
plt.ylabel("Value")
plt.legend()
plt.grid(True)
plt.show()
