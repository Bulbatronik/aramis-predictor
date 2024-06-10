import numpy as np
from scipy.ndimage import median_filter


def get_mse(true, pred, filter_size=None):
    mse_per_timestep = np.mean(np.square(true - pred), axis=1)
    if filter_size:
        mse_per_timestep = median_filter(mse_per_timestep, size=filter_size)
    return mse_per_timestep

def threshold(mse, quartile=0.95):
    return np.quantile(mse, quartile)

def precision_recall_f1(normal_mse, abnormal_mse, threshold):
    mse_total = np.concatenate((normal_mse, abnormal_mse))
    # TODO: Make sure you look only after the change point as a true positive 
    tp = sum(abnormal_mse > threshold)
    fp = sum(normal_mse > threshold)
    fn = sum(abnormal_mse < threshold)
    
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * (precision * recall) / (precision + recall)
    
    return precision, recall, f1
