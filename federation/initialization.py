from models.VAE_keras import VAE

def setup_clients(params): # initialize clients the same way
    vae_init = VAE(params) 
    weights_enc = vae_init.encoder.get_weights()
    weights_dec = vae_init.decoder.get_weights()
    # local models
    vae_clients = []
    for c in range(params['num_clients']):
        # set the weights of the local models to be the same as the global model
        new_model = VAE(params, name=f'client_{c}')
        new_model.encoder.set_weights(weights_enc)
        new_model.decoder.set_weights(weights_dec)
        vae_clients.append(new_model)
    return vae_clients

def setup_weights(vae_model, layers, params, part='encoder'):
    if layers:
        # store the global weights as dict of arrays
        weights_dict_global = {layers[i]: vae_model.get_layer(part).get_layer(name=layers[i]).get_weights() 
                               for i in range(len(layers))}
        # store the local weights as dict of lists of arrays
        weights_dict_clients = {layers[i]: [None for _ in range(params['num_clients'])] 
                                for i in range(len(layers))}
    else:
        # nothing to federate
        weights_dict_global = {}
        # nothing to federate
        weights_dict_clients = {}
        
    return weights_dict_global, weights_dict_clients