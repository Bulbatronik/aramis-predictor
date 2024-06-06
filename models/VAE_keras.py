import os 
import tensorflow as tf
from tensorflow import keras
#import keras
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
    
    def _get_encoder(self):
        # Build the encoder
        encoder_inputs = keras.Input(shape=(self.seq_len, self.feat_dim), name='input_enc') # (window_size, num_features)
        
        # loop forward through the hidden layers 
        x = encoder_inputs
        for i in range(len(self.hidden_layer_sizes)):
            return_sequences = i != len(self.hidden_layer_sizes) - 1 # Make it False for the last layer
            x = layers.LSTM(self.hidden_layer_sizes[i], return_sequences=return_sequences, name=f'lstm_enc_{i}')(x)
             
        z_mean = layers.Dense(self.latent_dim, name="z_mean")(x)
        z_log_var = layers.Dense(self.latent_dim, name="z_log_var")(x)
        z = Sampling(name='samp')([z_mean, z_log_var])
        
        encoder = keras.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")
        return encoder
    
    def _get_decoder(self):
        # Build the decoder
        latent_inputs = keras.Input(shape=(self.latent_dim, ), name='input_dec')
        x = layers.RepeatVector(self.seq_len, name='rep_vec')(latent_inputs)
        
        # loop backwards through the hidden layers
        return_sequences = True
        for i in range(len(self.hidden_layer_sizes) - 1, -1, -1):
            #return_sequences = i != 0
            x = layers.LSTM(self.hidden_layer_sizes[i], return_sequences=return_sequences, name=f'lstm_dec_{i}')(x)
    
        decoder_outputs = layers.TimeDistributed(layers.Dense(self.feat_dim), name='time_distr')(x)
        
        decoder = keras.Model(latent_inputs, decoder_outputs, name="decoder")
        return decoder
        
    def __init__(self, params, **kwargs):
        super().__init__(**kwargs)
        self.model_name = 'VAE'
        self.seq_len = params['window_size']
        self.feat_dim = params['num_features']
        self.latent_dim = params['latent_dim']
        self.hidden_layer_sizes = params['hidden_layer_sizes']
        self.rec_weight = params['rec_weight']
        self.kl_weight = params['kl_weight']
        
        self.encoder = self._get_encoder()
        self.decoder = self._get_decoder()
        
        self.optimizer = keras.optimizers.Adam(learning_rate=0.001) # TODO: SGD 
        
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

    def _get_reconstruction_loss(self, X, X_recons):
        def get_reconst_loss_by_axis(X, X_c, axis):
            x_r = tf.reduce_mean(X, axis=axis)
            x_c_r = tf.reduce_mean(X_recons, axis=axis)
            err = tf.math.squared_difference(x_r, x_c_r)
            loss = tf.reduce_sum(err)
            return loss

        # overall
        err = tf.math.squared_difference(X, X_recons)
        reconst_loss = tf.reduce_sum(err)

        reconst_loss += get_reconst_loss_by_axis(X, X_recons, axis=[2])  # by time axis
        # reconst_loss += get_reconst_loss_by_axis(X, X_recons, axis=[1])    # by feature axis
        return reconst_loss

    
    
    
    def train_step(self, data):
        with tf.GradientTape() as tape:
            z_mean, z_log_var, z = self.encoder(data)
            reconstruction = self.decoder(z)
            #reconstruction_loss = self.rec_weight * tf.reduce_mean(tf.reduce_sum(tf.square(data - reconstruction), axis=(1, 2))) #keras.losses.mean_squared_error(data, reconstruction)
            reconstruction_loss =  self._get_reconstruction_loss(data, reconstruction)
            kl_loss = -0.5 * (1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
            kl_loss =  tf.reduce_mean(tf.reduce_sum(kl_loss, axis=1))
            total_loss = self.rec_weight*reconstruction_loss + self.kl_weight*kl_loss # weight the losses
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
        _, _, z = self.encoder(x)
        decoded = self.decoder(z)
        return decoded
    
    
    def summary(self):
        self.encoder.summary()
        self.decoder.summary()
        
    def save(self, model_dir):
        os.makedirs(model_dir, exist_ok=True)
        
        encoder_wts = self.encoder.get_weights()
        decoder_wts = self.decoder.get_weights()
        
        joblib.dump(encoder_wts, os.path.join(model_dir, f'{self.model_name}_encoder_wts.h5'))
        joblib.dump(decoder_wts, os.path.join(model_dir, f'{self.model_name}_decoder_wts.h5'))
        
        dict_params = {
            "seq_len": self.seq_len,
            "feat_dim": self.feat_dim,
            "latent_dim": self.latent_dim,
            "reconstruction_wt": self.reconstruction_wt,
            "hidden_layer_sizes": list(self.hidden_layer_sizes),
        }
        params_file = os.path.join(model_dir, f"{self.model_name}_parameters.pkl")
        joblib.dump(dict_params, params_file)
        
        