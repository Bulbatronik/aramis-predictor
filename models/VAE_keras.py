import os 
import tensorflow as tf
from tensorflow import keras
import joblib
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
    

class VAE2(keras.Model):
    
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
    
    def _get_model(self):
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
        
        #encoder = keras.Model(encoder_inputs, [z_mean, z_log_var, z], name="encoder")

        # Build the decoder
        #latent_inputs = keras.Input(shape=(self.latent_dim, ), name='input_dec')
        x = layers.RepeatVector(self.seq_len, name='rep_vec')(z)
        
        # loop backwards through the hidden layers
        return_sequences = True
        for i in range(len(self.hidden_layer_sizes) - 1, -1, -1):
            #return_sequences = i != 0
            x = layers.LSTM(self.hidden_layer_sizes[i], return_sequences=return_sequences, name=f'lstm_dec_{i}')(x)
    
        decoder_outputs = layers.TimeDistributed(layers.Dense(self.feat_dim), name='time_distr')(x)
        
        vae = keras.Model(encoder_inputs, [decoder_outputs, z_mean, z_log_var], name="vae")
        #decoder = keras.Model(latent_inputs, decoder_outputs, name="decoder")
        return vae
    
    def __init__(self, params, name=None, **kwargs):
        super().__init__(**kwargs)
        self.model_name = name
        self.seq_len = params['window_size']
        self.feat_dim = params['num_features']
        self.latent_dim = params['latent_dim']
        self.hidden_layer_sizes = params['hidden_layer_sizes']
        self.rec_weight = params['rec_weight']
        self.kl_weight = params['kl_weight']
        self.learning_rate = params['learning_rate']
        
        #self.encoder = self._get_encoder()
        #self.decoder = self._get_decoder()
        self.model = self._get_model()   
        
        self.optimizer = keras.optimizers.SGD(learning_rate=self.learning_rate) # TODO: SGD 
        
        self.compile(optimizer=self.optimizer)
        
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
        self.rec_loss_tracker = keras.metrics.Mean(name="reconstruction_loss")
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.rec_loss_tracker,
            self.kl_loss_tracker,
        ]

    
    def train_step(self, data):
        with tf.GradientTape() as tape:
            #z_mean, z_log_var, z = self.encoder(data)
            #reconstruction = self.decoder(z)
            reconstruction, z_mean, z_log_var = self.model(data)
            reconstruction_loss = tf.reduce_mean(tf.keras.losses.mse(data, reconstruction), axis=-1) #reduce_sum
            #kl_loss = tf.reduce_mean(-0.5 * tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=1), axis=0) # Note: like this no explosion 
            kl_loss = -0.5 * tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=-1)
            total_loss = tf.reduce_mean(kl_loss + reconstruction_loss) #self.rec_weight*reconstruction_loss + self.kl_weight*kl_loss # weight the losses
        grads = tape.gradient(total_loss, self.trainable_weights)
        grads_clipped = [tf.clip_by_value(grad, -1.0, 1.0) for grad in grads]
        self.optimizer.apply_gradients(zip(grads_clipped, self.trainable_weights))
        
        self.total_loss_tracker.update_state(total_loss)
        self.rec_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.rec_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }
    
    def call(self, x):
        #_, _, z = self.encoder(x)
        #decoded = self.decoder(z)
        decoded, _, _ = self.model(x)
        if len(decoded.shape) == 1:
            decoded = decoded.reshape((1, -1))
        return decoded
    
    
    #def summary(self):
    #    self.encoder.summary()
    #    self.decoder.summary()
        
        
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
            "hidden_layer_sizes": list(self.hidden_layer_sizes),
            "rec_weight": self.rec_weight,
            "kl_weight": self.kl_weight,
            
            "model_name": self.model_name,
            "learning_rate": self.learning_rate,
            # get name of the optimizer
            "optimizer": self.optimizer.__class__.__name__,
        }
        params_file = os.path.join(model_dir, f"{self.model_name}_parameters.pkl")
        joblib.dump(dict_params, params_file)
        
        
    def load(self, model_dir):
        encoder_wts = joblib.load(
            os.path.join(model_dir, f"{self.model_name}_encoder_wts.h5")
        )
        decoder_wts = joblib.load(
            os.path.join(model_dir, f"{self.model_name}_decoder_wts.h5")
        )

        self.encoder.set_weights(encoder_wts)
        self.decoder.set_weights(decoder_wts)




class VAE(keras.Model):
    
    def __init__(self, params, name=None, **kwargs):
        super().__init__(**kwargs)
        self.model_name = name
        self.seq_len = params['window_size']
        self.feat_dim = params['num_features']
        self.latent_dim = params['latent_dim']
        self.hidden_layer_sizes = params['hidden_layer_sizes']
        self.rec_weight = params['rec_weight']
        self.kl_weight = params['kl_weight']
        self.learning_rate = params['learning_rate']
        
        #self.optimizer = keras.optimizers.SGD(learning_rate=self.learning_rate) # TODO: SGD
        # emcoder
        self.input_enc = keras.Input(shape=(self.seq_len, self.feat_dim), name='input_enc')
        self.lstm_enc0 = layers.LSTM(self.hidden_layer_sizes[0], return_sequences=True,  name='lstm_enc_0')#, input_shape=(self.seq_len, self.feat_dim))
        self.lstm_enc1 = layers.LSTM(self.hidden_layer_sizes[1], return_sequences=False, name='lstm_enc_1')
        
        # latent space
        self.z_mean = layers.Dense(self.latent_dim, name="z_mean")
        self.z_log_var = layers.Dense(self.latent_dim, name="z_log_var")
        self.samp = Sampling(name='samp')
        
        # decoder
        self.rep_vec = layers.RepeatVector(self.seq_len, name='rep_vec')
        self.lstm_dec0 = layers.LSTM(self.hidden_layer_sizes[1], return_sequences=True, name=f'lstm_dec_0')
        self.lstm_dec1 = layers.LSTM(self.hidden_layer_sizes[0], return_sequences=True, name=f'lstm_dec_1')
        self.time_distr = layers.TimeDistributed(layers.Dense(self.feat_dim), name='time_distr')
        
        self.total_loss_tracker = keras.metrics.Mean(name="total_loss")
        self.rec_loss_tracker = keras.metrics.Mean(name="reconstruction_loss")
        self.kl_loss_tracker = keras.metrics.Mean(name="kl_loss")   
        
        self.vae = self._get_model()
        
    def _get_model(self):
        # Encoder
        inp = self.input_enc
        x = self.lstm_enc0(inp)
        x = self.lstm_enc1(x)
        z_mean = self.z_mean(x)
        z_log_var = self.z_log_var(x)
        
        # Sample z from the mean and log variance
        z = self.samp([z_mean, z_log_var])

        #batch = tf.shape(z_mean)[0]
        #dim = tf.shape(z_mean)[1]
        #epsilon = tf.random.normal(shape=(batch, dim))
        #z = z_mean + tf.exp(0.5 * z_log_var) * epsilon
        
        # Pass the decoder
        x = self.rep_vec(z)
        x = self.lstm_dec0(x)
        x = self.lstm_dec1(x)
        decoded = self.time_distr(x)
        model = keras.Model(inp, [decoded, z_mean, z_log_var], name=self.name)
        return model
    
    def call(self, x):
        # Pass the input through the encoder
        """x = self.lstm_enc0(x)
        x = self.lstm_enc1(x)
        z_mean = self.z_mean(x)
        z_log_var = self.z_log_var(x)
        
        # Sample z from the mean and log variance
        batch = tf.shape(z_mean)[0]
        dim = tf.shape(z_mean)[1]
        epsilon = tf.random.normal(shape=(batch, dim))
        z = z_mean + tf.exp(0.5 * z_log_var) * epsilon
        
        # Pass the decoder
        x = self.rep_vec(z)
        x = self.lstm_dec0(x)
        x = self.lstm_dec1(x)
        decoded = self.time_distr(x)
        
        #kl_loss = -0.5 * tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=-1)
        #self.add_loss(tf.reduce_mean(kl_loss))
        return decoded, z_mean, z_log_var"""
        return self.vae(x)
    
    

    @property
    def metrics(self):
        return [
            self.total_loss_tracker,
            self.rec_loss_tracker,
            self.kl_loss_tracker,
        ]

    def train_step(self, data):
        with tf.GradientTape() as tape:
            reconstruction, z_mean, z_log_var = self(data)#self.call(data)
            #reconstruction_loss = tf.reduce_mean(tf.keras.losses.mse(data, reconstruction), axis=-1) #reduce_sum
            #kl_loss = -0.5 * tf.reduce_sum(1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var), axis=-1)
            #total_loss = tf.reduce_mean(kl_loss + reconstruction_loss)
            reconstruction_loss = self.rec_weight * keras.losses.mean_squared_error(data, reconstruction)
            kl_loss = -0.5 * (1 + z_log_var - tf.square(z_mean) - tf.exp(z_log_var))
            kl_loss = self.kl_weight * tf.reduce_mean(tf.reduce_sum(kl_loss, axis=1))
            total_loss = reconstruction_loss + kl_loss # weight the losses
        grads = tape.gradient(total_loss, self.trainable_weights)
        grads_clipped = [tf.clip_by_value(grad, -1.0, 1.0) for grad in grads]
        self.optimizer.apply_gradients(zip(grads_clipped, self.trainable_weights))
        
        self.total_loss_tracker.update_state(total_loss)
        self.rec_loss_tracker.update_state(reconstruction_loss)
        self.kl_loss_tracker.update_state(kl_loss)
        return {
            "loss": self.total_loss_tracker.result(),
            "reconstruction_loss": self.rec_loss_tracker.result(),
            "kl_loss": self.kl_loss_tracker.result(),
        }

    
    def save(self, model_dir):
        os.makedirs(model_dir, exist_ok=True)
        
        vae_wts = self.vae.get_weights()
        #decoder_wts = self.decoder.get_weights()
        
        joblib.dump(vae_wts, os.path.join(model_dir, f'{self.model_name}_wts.h5'))
         
        dict_params = {
            "seq_len": self.seq_len,
            "feat_dim": self.feat_dim,
            
            "latent_dim": self.latent_dim,
            "hidden_layer_sizes": list(self.hidden_layer_sizes),
            "rec_weight": self.rec_weight,
            "kl_weight": self.kl_weight,
            
            "model_name": self.model_name,
            "learning_rate": self.learning_rate,
            # get name of the optimizer
            "optimizer": self.optimizer.__class__.__name__,
        }
        params_file = os.path.join(model_dir, f"{self.model_name}_parameters.pkl")
        joblib.dump(dict_params, params_file)
        
        
    def load(self, model_dir):
        vae_wts = joblib.load(
            os.path.join(model_dir, f"{self.model_name}_wts.h5")
        )
        self.vae.set_weights(vae_wts)

