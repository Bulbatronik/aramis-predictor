import pandas as pd
import numpy as np
from tqdm import tqdm
from tabulate import tabulate


def find_transition_position(arr):
    """
    A function to find the index of the first encounter of "1"

    Inputs
    ------
        arr: array of zeros and ones
    """
    # there is a changepoint in the component
    for i in range(len(arr)):
        if arr[i] == 1:
            return int(i)
    # the component broke down the system by entering the abnormal state (4 abn -> failure of the system)  
    if len(arr) < 1000:
        return len(arr)
    # the component did not enter abmormal state -> no changepoint time
    return np.nan


def train_mat2csv(data, save_path):
    """
    Read a sensor data from a field of a .mat file to save it into a csv file

    Inputs
    ------
        data: numpy array containing trajectories and labels for each system
        save_path: path for saving the .csv file
    """
    DF = pd.DataFrame()

    for s, system in tqdm(
        enumerate(data), total=data.shape[0]
    ):  # loop over the systems
        trajectory, label = system
        trajectory = np.squeeze(trajectory)

        syst_id = (s + 1) * np.ones((label.shape[1], 1))
        timestamp = np.expand_dims(np.arange(label.shape[1]), axis=1)

        for c, comp in enumerate(
            trajectory
        ):  # loop over the components in the trajectory
            comp = comp.transpose()
            y = np.expand_dims(label[c, :], axis=1)
            comp_id = (c + 1) * np.ones((label.shape[1], 1))

            tau = find_transition_position(y) * np.ones((label.shape[1], 1))
            sensors = [f"s_{i}" for i in range(comp.shape[1])]
            columns = ["sys", "comp", "t"] + sensors + ["y", "tau"]
            df = pd.DataFrame(
                np.hstack((syst_id, comp_id, timestamp, comp, y, tau)), columns=columns
            )
            DF = pd.concat([DF, df], ignore_index=True)
    rows_to_int = ['sys', 'comp', 't', 'y', 'tau']
    DF[rows_to_int] = DF[rows_to_int].astype('Int64')
    DF.to_csv(save_path / "data/aramis_train.csv", index=False)
    
    
def create_sequences(df, window=50, stride=1, shuffle=False):
    """
    Args:
        df: inputdataframe
        window: window size of the input sequence
        stride : stride for data extraction
        shuffle : Flag to shuffle the data

    Returns:
        dataset: numpy array of shape (n_windows, window, n_features)
    """
    dataset = []
    for x in df['sens']:
        idx = 0
        while idx+window <= len(x):
            dataset.append(x[idx:idx+window])
            idx += stride
    dataset = np.array(dataset)
    if shuffle:
        np.random.shuffle(dataset)
    return dataset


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
