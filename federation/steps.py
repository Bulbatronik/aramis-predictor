from tensorflow import keras

def set_global_params(model, weights_dict_enc_global, weights_dict_dec_global):
    print('Setting global weights to the client model')
    # set global weights from the weights_dict_enc
    for layer_name, weights in weights_dict_enc_global.items():
        model.encoder.get_layer(name=layer_name).set_weights(weights)
    # set global weights from the weights_dict_dec
    for layer_name, weights in weights_dict_dec_global.items():
        model.decoder.get_layer(name=layer_name).set_weights(weights)
    #return model

    
def local_train(model, data, params):
    print('Training the client model')
    model.compile(optimizer=keras.optimizers.Adam(learning_rate=params['learning_rate']))
    model.fit(data, epochs=params['local_epochs'], batch_size=params['batch_size'], shuffle=True)

    
def store_local_weights(model, weights_dict_enc_clients, weights_dict_dec_clients, 
                        encoder_layers, decoder_layers, client_id):
    print('Extracting the weights of the client model')
    for layer_name in encoder_layers:
        weights_dict_enc_clients[layer_name][client_id] = model.encoder.get_layer(name=layer_name).get_weights()
    for layer_name in decoder_layers:
        weights_dict_dec_clients[layer_name][client_id] = model.decoder.get_layer(name=layer_name).get_weights()
    return weights_dict_enc_clients, weights_dict_dec_clients


def get_avg_weights(weights_dict_enc_global, weights_dict_dec_global, 
                    weights_dict_enc_clients, weights_dict_dec_clients, 
                    encoder_layers, decoder_layers, num_clients):
    
    def avg_weights(weights_dict_global, weights_dict_clients, layers, num_clients):  
        for layer_name in layers:
            for l in range(len(weights_dict_clients[layer_name][0])):
                for c in range(num_clients):
                    if l == 0:
                        weights_dict_global[layer_name][l] = weights_dict_clients[layer_name][c][l]
                    else:
                        weights_dict_global[layer_name][l] += weights_dict_clients[layer_name][c][l]
                weights_dict_global[layer_name][l] /= num_clients
        
        return weights_dict_global
    
    print('Averaging the weights')
    # get the average of the weights (encoder)
    print('Averaging the encoder weights')
    weights_dict_enc_global = avg_weights(weights_dict_enc_global, weights_dict_enc_clients, encoder_layers, num_clients)
    # get the average of the weights (decoder)
    print('Averaging the decoder weights')
    weights_dict_dec_global = avg_weights(weights_dict_dec_global, weights_dict_dec_clients, decoder_layers, num_clients)
    
    return weights_dict_enc_global, weights_dict_dec_global
    
    