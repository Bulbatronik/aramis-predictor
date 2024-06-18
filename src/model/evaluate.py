import numpy as np
from tqdm import tqdm
from sklearn.utils import shuffle
from skopt import gp_minimize
from skopt.space import Real
from skopt.utils import use_named_args

from ..utils.metric.tools import mse, precision_recall_f1
from ..dataset.preprocess import create_sequences
from ..dataset.postprocess import reconstruct_time_series

# Define the range for the threshold

def eval_model(model, data, PARAMS):
    normal_mse = np.array([])
    abnormal_mse = np.array([])
    
    data = shuffle(data)
    for i in tqdm(range(len(data))):
        test_seq = data.iloc[[i]] 
        label = test_seq['tau'].values[0]
        
        test_seq_wind = create_sequences(test_seq, window=PARAMS['window_size'], stride=PARAMS['stride'], shuffle=False)

        decoded_data, _, _ = model.predict(test_seq_wind, verbose=0)

        test_flat = reconstruct_time_series(test_seq_wind, PARAMS['window_size'], PARAMS['stride'])
        predict_flat = reconstruct_time_series(decoded_data, PARAMS['window_size'], PARAMS['stride'])

        mse_filtered = mse(test_flat, predict_flat, filter_size=PARAMS['filter_size'])
        
        # TODO: ise parameter detla instead of tau
        if np.isnan(label): # if normal, store all the normal mse
            normal_mse = np.concatenate((normal_mse, mse_filtered))
        else: # if abnormal, store the first 'label' mse as normal and the rest as abnormal
            normal_mse = np.concatenate((normal_mse, mse_filtered[:int(label)]))
            abnormal_mse = np.concatenate((abnormal_mse, mse_filtered[int(label):]))
            
    return normal_mse, abnormal_mse


def select_best_threshold(normal_mse, abnormal_mse):
     threshold_range = Real(0, 0.95*max(abnormal_mse), name='threshold')
     
     # Define the objective function
     @use_named_args([threshold_range])
     def objective(threshold):
          _, _, f1 = precision_recall_f1(normal_mse, abnormal_mse, threshold)
          #print(f"Threshold: {threshold:.2f}, Precision: {p:.2f}, Recall: {r:.2f}, F1: {f1:.2f}")
          return -f1
     
     # Run Bayesian Optimization
     res = gp_minimize(objective, [threshold_range], n_calls=50, random_state=42)

     # Best threshold
     best_threshold = res.x[0]
     return best_threshold