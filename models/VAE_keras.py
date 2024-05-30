import tensorflow as tf
from tensorflow import keras
#from tensorflow.keras import layers
from keras import layers

# Create a sampling layer
class Sampling(layers.Layer):
    """Uses (z_mean, z_log_var) to sample z, the vector encoding a digit."""

    def call(self, inputs):
        z_mean, z_log_var = inputs
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        return z_mean + tf.exp(0.5 * z_log_var) * epsilon


class VAE(keras.Model):
    
    def init_encoder(self, params, summary):
        # Build the encoder
        encoder_inputs = keras.Input(shape=(params['window_size'], params['num_features'])) # (window_size, num_features) 
        x = layers.LSTM(params['num_neur1'], return_sequences=True)(encoder_inputs)
        x = layers.LSTM(params['num_neur2'])(x)

        z_mean = layers.Dense(params['latent_dim'], name="z_mean")(x)
        z_log_var = layers.Dense(params['latent_dim'], name="z_log_var")(x)
        z = Sampling()([z_mean, z_log_var])
        encoder = keras.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")
        if summary:
            encoder.summary()
        return encoder
        
    def init_decoder(self, params, summary):
        # Build the decoder
        latent_inputs = keras.Input(shape=(params['latent_dim'],))
        x = layers.RepeatVector(params['window_size'])(latent_inputs)

        x = layers.LSTM(params['num_neur2'], return_sequences=True)(x)
        x = layers.LSTM(params['num_neur1'], return_sequences=True)(x)
        decoder_outputs = layers.TimeDistributed(layers.Dense(params['num_features']))(x)
        decoder = keras.Model(latent_inputs, decoder_outputs, name="decoder")
        if summary:
            decoder.summary()
        return decoder
        
    def __init__(self, params, kl_weight=1, rec_weight=1, summary=False, **kwargs):
        super().__init__(**kwargs)
        self.encoder = self.init_encoder(params, summary)
        self.decoder = self.init_decoder(params, summary),
        self.kl_weight = kl_weight
        self.rec_weight = rec_weight # NUM_FEATURES*WINDOW_SIZE
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
        self.reconstruction_loss_tracker = keras.metrics.Mean(
            name="reconstruction_loss"
        )
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.reconstruction_loss_tracker,
            self.kl_loss_tracker,
        ]

    def train_step(self, data):
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(data)
            reconstruction = self.decoder(z)
            reconstruction_loss = self.rec_weight * keras.losses.mean_squared_error(data, reconstruction)
            kl_loss = -0.5 * (1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
            kl_loss = self.kl_weight * tf.reduce_mean(tf.reduce_sum(kl_loss, axis=1))
            total_loss = reconstruction_loss + kl_loss # weight the losses
        grads = tape.gradient(total_loss, self.trainable_weights)
        self.optimizer.apply_gradients(zip(grads, self.trainable_weights))
        self.total_loss_tracker.update_state(total_loss)
        self.reconstruction_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.reconstruction_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }
    
    def call(self, x):
        _, _, encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded