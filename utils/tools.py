import numpy as np
from scipy.ndimage import median_filter


def get_mse(true, pred, filter=False, filter_size=9):
    mse_per_timestep = np.mean(np.square(true - pred), axis=1)
    if filter:
        mse_per_timestep = median_filter(mse_per_timestep, size=filter_size)
    return mse_per_timestep

def threshold(mse, quartile=0.95):
    return np.quantile(mse, quartile)

def precision_recall(normal_mse, abnormal_mse, threshold):
    mse_total = np.concatenate((normal_mse, abnormal_mse))

    tp = sum(abnormal_mse > threshold)
    fp = sum(normal_mse > threshold)
    fn = sum(abnormal_mse < threshold)
    
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    return precision, recall
