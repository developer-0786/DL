# Program 12: Transformer-based Model for Text Classification

# Import required libraries
import tensorflow as tf
from tensorflow.keras.layers import Input, Dense, Dropout
from tensorflow.keras.layers import LayerNormalization
from tensorflow.keras.layers import MultiHeadAttention
from tensorflow.keras.layers import GlobalAveragePooling1D
from tensorflow.keras.models import Model
import numpy as np

# Parameters
num_samples = 1000
sequence_length = 20
embedding_dim = 64
num_heads = 4
ff_dim = 128
num_classes = 2

# Generate dummy sequence data
X = np.random.random(
    (num_samples, sequence_length, embedding_dim)
)

y = np.random.randint(
    0, num_classes,
    size=(num_samples,)
)

# -------------------------------
# Transformer Encoder Block
# -------------------------------
inputs = Input(shape=(sequence_length, embedding_dim))

# Multi-Head Attention
attention_output = MultiHeadAttention(
    num_heads=num_heads,
    key_dim=embedding_dim
)(inputs, inputs)

attention_output = Dropout(0.1)(attention_output)
attention_output = LayerNormalization(epsilon=1e-6)(
    inputs + attention_output
)

# Feed Forward Network
ffn = Dense(ff_dim, activation='relu')(attention_output)
ffn = Dense(embedding_dim)(ffn)

ffn_output = Dropout(0.1)(ffn)
transformer_output = LayerNormalization(epsilon=1e-6)(
    attention_output + ffn_output
)

# Classification Head
x = GlobalAveragePooling1D()(transformer_output)
x = Dense(64, activation='relu')(x)
outputs = Dense(num_classes, activation='softmax')(x)

# Final Model
model = Model(inputs=inputs, outputs=outputs)

# Compile model
model.compile(
    optimizer='adam',
    loss='sparse_categorical_crossentropy',
    metrics=['accuracy']
)

# Train model
print("Training Transformer Model...")

model.fit(
    X, y,
    epochs=10,
    batch_size=32,
    verbose=1
)

# Evaluate model
loss, accuracy = model.evaluate(X, y, verbose=0)

print("\nTransformer Model Accuracy:", accuracy)

# Comparison values (example)
rnn_accuracy = 0.88
lstm_accuracy = 0.92

print("\nPerformance Comparison")
print("----------------------------------")
print(f"Simple RNN Accuracy  : {rnn_accuracy}")
print(f"LSTM Accuracy        : {lstm_accuracy}")
print(f"Transformer Accuracy : {accuracy:.4f}")
