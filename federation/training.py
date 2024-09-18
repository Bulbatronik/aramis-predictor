from .steps import set_global_params, local_train, store_local_weights, get_avg_weights

def FL_vae_training(params, models_clients, x_train_clients, 
                    weights_dict_enc_global, weights_dict_dec_global, 
                    weights_dict_enc_clients, weights_dict_dec_clients, 
                    encoder_layers, decoder_layers):
    
    # federated learning (FedAvg)
    for r in range(params['num_rounds']):
        # begin round
        print(f"Round {r}/{params['num_rounds']}")
        for c in range(params['num_clients']):
            # begin client
            print(f"Client {c}")
            # set global weights to the client model
            set_global_params(models_clients[c], weights_dict_enc_global, weights_dict_dec_global) 
            # train local models            
            #local_train(models_clients[c], x_train_clients[c], params)
            models_clients[c].fit(x_train_clients[c], epochs=params['local_epochs'], batch_size=params['batch_size'], shuffle=True)
            # store local weights
            weights_dict_enc_clients, weights_dict_dec_clients = store_local_weights(models_clients[c], weights_dict_enc_clients, weights_dict_dec_clients, 
                                                                                     encoder_layers, decoder_layers, c)
        # set global weights to the average of the local weights
        weights_dict_enc_global, weights_dict_dec_global = get_avg_weights(weights_dict_enc_global, weights_dict_dec_global,
                                                  weights_dict_enc_clients, weights_dict_dec_clients, 
                                                  encoder_layers, decoder_layers, params['num_clients'])
        print('Global weights (encoder)')
        print(weights_dict_enc_global)
        print('Global weights (decoder)')  
        print(weights_dict_dec_global)
        print("\n\n")
        
    return weights_dict_enc_global, weights_dict_dec_global, models_clients