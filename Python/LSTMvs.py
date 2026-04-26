# Program 9: LSTM vs Simple RNN for Long-Sequence Learning

# Import required libraries
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, LSTM, Dense

# Generate sample time-series data (sine wave)
data = np.sin(np.arange(0, 200, 0.1))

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

seq_length = 50
X, y = create_sequences(data, seq_length)

# Split dataset
train_size = int(len(X) * 0.8)

X_train = X[:train_size]
X_test = X[train_size:]

y_train = y[:train_size]
y_test = y[train_size:]

# -------------------------------
# Simple RNN Model
# -------------------------------
rnn_model = Sequential()

rnn_model.add(SimpleRNN(50,
                        activation='tanh',
                        input_shape=(seq_length, 1)))

rnn_model.add(Dense(1))

rnn_model.compile(optimizer='adam',
                  loss='mean_squared_error')

print("Training Simple RNN...")
rnn_model.fit(X_train, y_train,
              epochs=20,
              batch_size=32,
              verbose=0)

rnn_predictions = rnn_model.predict(X_test)

# -------------------------------
# LSTM Model
# -------------------------------
lstm_model = Sequential()

lstm_model.add(LSTM(50,
                    activation='tanh',
                    input_shape=(seq_length, 1)))

lstm_model.add(Dense(1))

lstm_model.compile(optimizer='adam',
                   loss='mean_squared_error')

print("\nTraining LSTM...")
lstm_model.fit(X_train, y_train,
               epochs=20,
               batch_size=32,
               verbose=0)

lstm_predictions = lstm_model.predict(X_test)

# Reverse normalization
rnn_predictions = scaler.inverse_transform(rnn_predictions)
lstm_predictions = scaler.inverse_transform(lstm_predictions)
y_test_actual = scaler.inverse_transform(y_test)

# Calculate MSE
rnn_mse = np.mean((y_test_actual - rnn_predictions) ** 2)
lstm_mse = np.mean((y_test_actual - lstm_predictions) ** 2)

# Display results
print("\nPerformance Comparison")
print("----------------------------------")
print(f"Simple RNN MSE: {rnn_mse:.6f}")
print(f"LSTM MSE: {lstm_mse:.6f}")

# Plot comparison
plt.figure(figsize=(10, 6))
plt.plot(y_test_actual, label='Actual Values')
plt.plot(rnn_predictions, label='Simple RNN Prediction')
plt.plot(lstm_predictions, label='LSTM Prediction')
plt.title("LSTM vs Simple RNN Comparison")
plt.xlabel("Time")
plt.ylabel("Value")
plt.legend()
plt.grid(True)
plt.show()
