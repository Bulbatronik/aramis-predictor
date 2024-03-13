import pandas as pd
import numpy as np
from tqdm import tqdm
from tabulate import tabulate


def create_sequences(df_client, window=20, stride=10):
    # Sanity check to avoid runtime errors
    assert window % stride == 0
    dataset = []
    labels = []
    gk = df_client.drop(columns=["tau", "timestamp"]).groupby(["system", "component"])
    for _, data in tqdm(gk):
        data.drop(columns=["system", "component"], inplace=True)
        
        x = data.iloc[:,:-1].values
        y = data.iloc[:, -1]
        
        idx = 0
        while idx+window <= len(x):
            dataset.append(x[idx:idx+window])
            labels.append(y[idx:idx+window])
            idx += stride
    dataset = np.array(dataset)
    labels = np.array(labels)
    print(dataset.shape, labels.shape)
    return dataset, labels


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
    
    
    # if len(arr) < 1000: # broke down
    #     return len(arr)
    
    #for i in range(len(arr)):
    #    if arr[i] == 1:
    #        return int(i)
    #return np.nan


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
    #DF.columns = df.columns.map(lambda x: x.lower())
    rows_to_int = ['sys', 'comp', 't', 'y', 'tau']
    DF[rows_to_int] = DF[rows_to_int].astype('Int64')
    DF.to_csv(save_path / "data/aramis_train.csv", index=False)


def get_dataset_one_component(dataframe, window, stride):
    """
    A function to create sequences from the dataframe for the one component of each system
    """
    dataset = []
    labels = []
    gk = dataframe.drop(columns=["tau", "t"]).groupby(["sys", "comp"])
    for _, data in tqdm(gk):
        data.drop(columns=["sys", "comp"], inplace=True) 
        x = data.iloc[:,:-1].values
        y = data.iloc[:, -1]
        
        idx = 0
        while idx+window <= len(x):
            dataset.append(x[idx:idx+window])
            labels.append(int(np.any(y[idx:idx+window] == 1)))
            idx += stride
    dataset = np.array(dataset)
    labels = np.array(labels)
    result_df = pd.DataFrame({"Count": np.bincount(labels), "Perccentage": np.bincount(labels)/sum(np.bincount(labels))})
    print(tabulate(result_df, headers='keys', tablefmt='fancy_grid'))
    print(dataset.shape, labels.shape)
    return dataset, labels

def get_dataset_four_components(dataframe, window, stride):
    """
    A function to create sequences from the dataframe for the four components of each system
    """
    dataset = []
    labels = []
    gk = dataframe.groupby(["sys"])
    for _, group in tqdm(gk):
        data = group.pivot(index='t', columns=['comp']).sort_index(level='comp', axis=1)#, inplace=True)#.drop(columns=[('sys', i+1) for i in range(4)])
        x_feat = [(f's_{i}', j) for j in range(1, 5) for i in range (10)]
        y_feat = [(f'y', j) for j in range(1, 5)]
        
        x = data[x_feat].values
        y = data[y_feat].values
        
        idx = 0
        while idx+window <= len(x):
            dataset.append(x[idx:idx+window])
            labels.append(np.any(y[idx:idx+window], axis=0).astype(int))
            idx += stride
    dataset = np.array(dataset)
    labels = np.array(labels)
    counts = np.bincount([item for sublist in labels for item in sublist])
    result_df = pd.DataFrame({"Count": counts, "Perccentage": counts/sum(counts)})
    print(tabulate(result_df, headers='keys', tablefmt='fancy_grid'))
    print(dataset.shape, labels.shape)
    return dataset, labels