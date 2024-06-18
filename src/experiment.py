import os
import logging
import warnings

import random
import numpy as np
import tensorflow as tf
from tensorflow import keras



def surpress_warnings():
    # Suppress warnings
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '3'
    warnings.simplefilter(action='ignore', category=FutureWarning)
    warnings.simplefilter(action='ignore', category=Warning)
    tf.get_logger().setLevel('INFO')
    tf.autograph.set_verbosity(0)

    tf.get_logger().setLevel(logging.ERROR)
    tf.get_logger().setLevel('ERROR')
    tf.compat.v1.logging.set_verbosity(tf.compat.v1.logging.ERROR)

# Random seed for reproducibility
def set_seed(seed):
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    tf.random.set_seed(seed)
    tf.compat.v1.set_random_seed(seed)
    
    
PARAMS = {
    # reproducibility
    'seed': None,
    
    # data
    'window_size': 20,#100,
    'stride': 5,#50,
    'num_features': 10, # sensors
    
    # model
    'filter_size': 15,
    'latent_dim': 4,
    'hidden_layer_sizes': [256, 128], 
    'kl_weight': 1,
    'rec_weight' : 1,
    
    # training
    'batch_size': 2*64,
    'learning_rate': 10e-3,
    'epochs': 25,
    
    # federation
    'num_clients': 5,
    'num_rounds': 30,
    'local_epochs': 5,

}
PARAMS['optimizer'] = keras.optimizers.Adam(learning_rate=PARAMS['learning_rate']) # SGD
PARAMS['rec_weight'] = PARAMS['num_features']*PARAMS['window_size']