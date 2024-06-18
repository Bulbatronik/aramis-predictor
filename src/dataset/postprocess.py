import numpy as np

def reconstruct_time_series(windowed_data, window_size, stride):
    """
    Args:
        windowed_data: data of shape (n_windows, window, n_features)
        window_size: window size of the input sequence
        stride: stride for data extraction

    Returns:
        reconstructed_data: numpy array of shape (time_length, n_features)
    """
    result = np.nan*np.zeros(shape=((windowed_data.shape[0]-1)*stride+window_size, windowed_data.shape[0], windowed_data.shape[2])) # (time_length, num_windows, num_features)
    
    for index, window in enumerate(windowed_data):
        start_idx = index * stride
        end_idx = start_idx + window_size
        
        result[start_idx:end_idx, index, :] = window

    
    reconstructed_data_max = np.nanmax(result, axis=1) # max pooling
    reconstructed_data_min = np.nanmin(result, axis=1) # min pooling
    reconstructed_data = np.where(np.abs(reconstructed_data_max) > np.abs(reconstructed_data_min), reconstructed_data_max, reconstructed_data_min)
    return reconstructed_data # last window is not complete -> can't be reconstructed