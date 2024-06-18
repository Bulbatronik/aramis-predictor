import os
from pathlib import Path

import pandas as pd
from src.experiment import PARAMS, set_seed, surpress_warnings
from src.dataset.preprocess import group_data, train_test_valid_split
from src.scenarios.centralized import Centralized

def main():
    # Set the seed for reproducibility
    PARAMS['seed'] = 42
    set_seed(PARAMS['seed'])
    
    # Suppress warnings
    surpress_warnings()
    
    # Create the folders for the data
    DATA_BASE = Path('src/data')
    DATA_CSV_PATH = DATA_BASE / 'preprocessed'
    
    # Convert the data to a format that can be used by the model
    if not os.path.exists('src/data/preprocessed'):
        from src.dataset.preprocess import create_dataset
        print('Creating dataset')    
        # Load the raw data
        RAW_PATH = DATA_BASE / ' train.mat'
        os.makedirs(DATA_CSV_PATH, exist_ok=True)
        create_dataset(RAW_PATH, DATA_CSV_PATH)

    # Create the folder for the results
    RESULTS_PATH = Path('src/results') / f"experiment_{PARAMS['seed']}"
    os.makedirs(RESULTS_PATH, exist_ok=True)
    
    # Store the evaluation metrics
    eval_df = pd.DataFrame(columns=['precision', 'recall', 'f1'])    
    
    # Load the data and flatten it
    df_ = pd.read_csv(DATA_CSV_PATH / 'train.csv')
    df = group_data(df_) 
    
    # Split the data into training and testing
    train, test, valid = train_test_valid_split(df, PARAMS, norm_in_test_val=20)
    print(f"Train shape: {train.shape}, Normal: {train[train['abn'] == False].shape}, Abnormal: {train[train['abn'] == True].shape}")
    #print(train.columns)
    print(f"Test shape: {test.shape}, Normal: {test[test['abn'] == False].shape}, Abnormal: {test[test['abn'] == True].shape}")
    #print(test.columns)
    print(f"Valid shape: {valid.shape}, Normal: {valid[valid['abn'] == False].shape}, Abnormal: {valid[valid['abn'] == True].shape}")
    #print(valid.columns)

    
    # Run the centralized scenario and store the results
    eval_df.loc['centralized'] = [Centralized(PARAMS, train, valid, test, RESULTS_PATH).run(RESULTS_PATH)]

    
    
    
    
    
if __name__ == '__main__':
    
    # ALGORITHMS
    # 1) Run a data generator if the data is not present and make the required folders
    
    # create folders
    # check if folder with preprocessed data exists
    # if not, create it
    
    #os.makedirs('data', exist_ok=True)
    
    # 2) Set parameters for the algorithm
    
    # 3) 3.1 Train; 3.2 test; 3.3 visualize; 3.4 save
    # a) Centralized
    # b) Isolated
    # c) Federated (encoder)
    # d) Federated (decoder)
    # e) Federated (both)
    
    
    main()