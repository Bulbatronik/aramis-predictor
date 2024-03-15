import tensorflow as tf
from tensorflow.keras.layers import Input, LSTM, Dense, Lambda
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import pandas as pd

# Define RNN-VAE hyperparameters
time_steps = 50  # Length of sequences
input_dim = 4  # Number of sensor features
latent_dim = 16  # Dimension of latent space
batch_size = 32
num_epochs = 100

# stride for overlapping windows
stride = 10

# Data preprocessing function
def preprocess_data(data_file):
    data = pd.read_csv(data_file)
    features = data[["sensor1", "sensor2", "sensor3", "sensor4"]]
    labels = data["anomaly"].replace(0, -1)

    scaler = StandardScaler()
    scaled_features = scaler.fit_transform(features)

    sequences_X, sequences_y = [], []
    for i in range(0, len(data) - time_steps + 1, stride):
        seq_x = scaled_features[i:i + time_steps]
        seq_y = labels[i + time_steps - 1]
        sequences_X.append(seq_x)
        sequences_y.append(seq_y)

    X_train, X_test, y_train, y_test = train_test_split(sequences_X, sequences_y, test_size=0.2)

    return X_train, X_test, y_train, y_test, scaler


# Define sampling function
def sampling(args):
    z_mean, z_log_var = args
    epsilon = tf.random.normal(shape=(batch_size, latent_dim))
    return z_mean + tf.exp(0.5 * z_log_var) * epsilon

# Build the RNN-VAE model
encoder_inputs = Input(shape=(time_steps, input_dim))
decoder_inputs = Input(shape=(time_steps, latent_dim))

encoder = LSTM(latent_dim, return_sequences=True)(encoder_inputs)
z_mean = Dense(latent_dim)(encoder)
z_log_var = Dense(latent_dim)(encoder)

z = Lambda(sampling)([z_mean, z_log_var])

decoder = LSTM(latent_dim, return_sequences=True)(decoder_inputs)
outputs = Dense(input_dim, activation='softmax')(decoder)

vae = tf.keras.Model(inputs=[encoder_inputs, z], outputs=outputs)

reconstruction_loss = tf.keras.losses.MeanSquaredError()

def vae_loss(y_true, y_pred):
    reconstruction_loss_value = reconstruction_loss(y_true, y_pred)
    kl_loss_value = -0.5 * tf.reduce_mean(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
    return reconstruction_loss_value + kl_loss_value

vae.compile(optimizer='adam', loss=vae_loss)

# Load and preprocess data
X_train, X_test, y_train, y_test, scaler = preprocess_data("your_data.csv")

# Train the model
vae.fit([X_train, X_train], X_train, epochs=num_epochs, batch_size=batch_size)

# Make predictions
def predict_anomaly(input_data):
    # Preprocess input data
    processed_input = scaler.transform(input_data.reshape(1, -1))

    # Encode the input
    latent_vector = encoder.predict(processed_input)

    # Sample from the latent space
    sampled_latent_vector = sampling([latent_vector, latent_vector])

    # Decode the latent vector
    predicted_sequence = decoder.predict(sampled_latent_vector)

    # Obtain anomaly prediction (e.g., using threshold on probability)
    predicted_anomaly = predicted_sequence[0][-1] > 0.5  # Example threshold

    return predicted_anomaly

# Example prediction usage
new_data = [1, 2, 3, 4]  # Replace with your sensor data
is_anomaly = predict_anomaly(new_data)

if is_anomaly:
    print("Anomaly detected!")