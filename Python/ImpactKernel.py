# Program 7: Impact of Kernel Size, Filters, and Pooling Layers on CNN Performance

# Import required libraries
import tensorflow as tf
import time
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D
from tensorflow.keras.layers import Flatten, Dense
from tensorflow.keras.datasets import mnist

# Load MNIST dataset
(X_train, y_train), (X_test, y_test) = mnist.load_data()

# Normalize data
X_train = X_train / 255.0
X_test = X_test / 255.0

# Reshape for CNN input
X_train = X_train.reshape(-1, 28, 28, 1)
X_test = X_test.reshape(-1, 28, 28, 1)

# Function to build CNN model
def build_model(kernel_size, filters, use_pooling):
    model = Sequential()

    model.add(Conv2D(filters=filters,
                     kernel_size=(kernel_size, kernel_size),
                     activation='relu',
                     input_shape=(28, 28, 1)))

    if use_pooling:
        model.add(MaxPooling2D(pool_size=(2, 2)))

    model.add(Flatten())
    model.add(Dense(64, activation='relu'))
    model.add(Dense(10, activation='softmax'))

    model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])
    return model

# Different configurations
configs = [
    {"kernel_size": 3, "filters": 32, "pooling": True},
    {"kernel_size": 5, "filters": 32, "pooling": True},
    {"kernel_size": 3, "filters": 64, "pooling": True},
    {"kernel_size": 3, "filters": 32, "pooling": False}
]

# Train and evaluate each configuration
for config in configs:
    print("\n--------------------------------------")
    print(f"Kernel Size: {config['kernel_size']}")
    print(f"Filters: {config['filters']}")
    print(f"Pooling: {config['pooling']}")

    model = build_model(config['kernel_size'],
                        config['filters'],
                        config['pooling'])

    start_time = time.time()

    model.fit(X_train, y_train,
              epochs=3,
              batch_size=64,
              validation_data=(X_test, y_test),
              verbose=0)

    training_time = time.time() - start_time

    loss, accuracy = model.evaluate(X_test, y_test, verbose=0)

    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"Training Time: {training_time:.2f} seconds")
