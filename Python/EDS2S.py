# Program 10: Encoder-Decoder Architecture for Sequence-to-Sequence Task

# Import required libraries
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, LSTM, Dense

# Parameters
num_samples = 1000
input_dim = 10
output_dim = 10
latent_dim = 64
timesteps = 5

# Generate dummy sequence data
encoder_input_data = np.random.random(
    (num_samples, timesteps, input_dim)
)

decoder_input_data = np.random.random(
    (num_samples, timesteps, output_dim)
)

decoder_target_data = np.random.random(
    (num_samples, timesteps, output_dim)
)

# -------------------------------
# Encoder
# -------------------------------
encoder_inputs = Input(shape=(timesteps, input_dim))

encoder_lstm = LSTM(latent_dim, return_state=True)

encoder_outputs, state_h, state_c = encoder_lstm(encoder_inputs)

encoder_states = [state_h, state_c]

# -------------------------------
# Decoder
# -------------------------------
decoder_inputs = Input(shape=(timesteps, output_dim))

decoder_lstm = LSTM(latent_dim,
                    return_sequences=True,
                    return_state=True)

decoder_outputs, _, _ = decoder_lstm(
    decoder_inputs,
    initial_state=encoder_states
)

decoder_dense = Dense(output_dim, activation='softmax')
decoder_outputs = decoder_dense(decoder_outputs)

# Final Model
model = Model([encoder_inputs, decoder_inputs], decoder_outputs)

# Compile model
model.compile(optimizer='adam',
              loss='categorical_crossentropy',
              metrics=['accuracy'])

# Train model
print("Training Encoder-Decoder Model...")

model.fit([encoder_input_data, decoder_input_data],
          decoder_target_data,
          epochs=10,
          batch_size=32,
          verbose=1)

# Evaluate model
loss, accuracy = model.evaluate(
    [encoder_input_data, decoder_input_data],
    decoder_target_data,
    verbose=0
)

print("\nModel Accuracy:", accuracy)
