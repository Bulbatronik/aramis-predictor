import pandas as pd
import numpy as np
from tqdm import tqdm
from tabulate import tabulate
import os
import sys
import numpy as np
import scipy.io as sio
from pathlib import Path
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split

def _read_mat_file(file_path):
    """
    Read a .mat file and return the data

    Inputs
    ------
        file_path: path to the .mat file
    """
    train_mat = np.squeeze(sio.loadmat(file_path).get("Train_data"))
    return train_mat


def _find_transition_position(arr):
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
    # the component did not enter abnormal state -> no changepoint time
    return np.nan


def create_dataset(data_path, save_path):
    """
    Read a sensor data from a field of a .mat file to save it into a csv file

    Inputs
    ------
        data_path: path of the original .mat file
        save_path: path for saving the .csv file
    """
    data = _read_mat_file(data_path)
    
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

            tau = _find_transition_position(y) * np.ones((label.shape[1], 1))
            sensors = [f"s_{i}" for i in range(comp.shape[1])]
            columns = ["sys", "comp", "t"] + sensors + ["y", "tau"]
            df = pd.DataFrame(
                np.hstack((syst_id, comp_id, timestamp, comp, y, tau)), columns=columns
            )
            DF = pd.concat([DF, df], ignore_index=True)
    rows_to_int = ['sys', 'comp', 't', 'y', 'tau']
    DF[rows_to_int] = DF[rows_to_int].astype('Int64')
    DF.to_csv(save_path / "train.csv", index=False)


def group_data(data):
    """
    Args:
        data: input dataframe of a flat format
    
    Returns:
        df: aggregated by systems and components dataframe.
        column 'sens' contains the sensor values (shape: (n_sensors, n_time_steps)),
        column 'y' contains the label (shape: (n_time_steps, )),
    """
    df = pd.DataFrame()
    gk = data.groupby(["sys", "comp"])

    for _, group in gk:
        aggregate_values = {
            'sys': group['sys'].iloc[0],
            'comp': group['comp'].iloc[0],
            'sens': [group[[f's_{i}' for i in range(10)]].values],
            'y': [group['y'].values],
            'tau': group['tau'].iloc[0],
            'abn': not np.isnan(group['tau'].iloc[0]) # abnormal if non nan
            }
        df = pd.concat([df, pd.DataFrame(aggregate_values)], ignore_index=True)
    return df


def create_sequences(df, window=50, stride=1, shuffle=False):
    """
    Args:
        df: input dataframe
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


def train_test_valid_split(df, PARAMS, norm_in_test_val=20):
    comp_norm = df[df['tau'].isna()] # normal components
    comp_abn = df[df['tau'].notna()] # abnormal components

    # shuffle the data
    comp_norm = shuffle(comp_norm, random_state=PARAMS['seed'])#, random_state=seed+1)
    comp_abn = shuffle(comp_abn, random_state=PARAMS['seed'])#, random_state=seed+2)
    
    train = comp_norm.iloc[norm_in_test_val:].reset_index().drop(columns='index')
    # some normal components should go for testing
    comp_norm_test = comp_norm.iloc[:norm_in_test_val] 
    df_test = pd.concat([comp_norm_test, comp_abn], ignore_index=True)

    train = shuffle(train, random_state=PARAMS['seed'])
    df_test = shuffle(df_test, random_state=PARAMS['seed'])
    # test for final test, valid for threshold selection
    test, valid = train_test_split(df_test, test_size=0.8, stratify=df_test['abn'], random_state=PARAMS['seed']) # test_size = 'valid_size'
    return train, test, valid

