import os
import pandas as pd
from pathlib import Path
import random
from data_preprocessing.utils import get_dataset_one_component, get_dataset_four_components
from parameters.param import SYSTEMS, SYSTEMS_VAL, WINDOW, STRIDE, EPOCHS,  BATCH_SIZE, VERBOSE
from model import LSTM

BASE = Path(os.getcwd())
SAVE_PATH = BASE/'figures'

if not os.path.exists(SAVE_PATH):
    os.makedirs(SAVE_PATH)

if __name__ == "__main__":
    # 0) Fix the seed and define the parameters
    random.seed(42)
    # 1) Load the data
    df = pd.read_csv(BASE/'data/aramis_train.csv')

    # 2) Split the data into train and valation sets
    sys_list = list(range(1, SYSTEMS + 1))
    random.shuffle(sys_list)
    sys_train, sys_valid = sys_list[SYSTEMS_VAL:], sys_list[:SYSTEMS_VAL]

    df_train = df.query('sys in @sys_train')
    df_valid = df.query('sys in @sys_valid')

    # Part 1: One component
    # 3.1) Create sequences for training and testing (one component)
    X_train, y_train = get_dataset_one_component(df_train, WINDOW, STRIDE)
    X_valid, y_valid = get_dataset_one_component(df_valid, WINDOW, STRIDE)

    # 4.1) Create an LSTM model
    model_1 = LSTM.get_lstm(X_train.shape[1:], n_outputs=1)
    
    # 5.1) Train the model on the data
    model_1.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_data=(X_valid, y_valid), verbose=VERBOSE)

    # 6.1) Check the performance of the model
    y_pred  = model_1.predict(X_valid)
    y_pred = y_pred.round()

    LSTM.get_stat_multiclass(y_valid, y_pred, SAVE_PATH)

    ###############################################

    # Part 2: Four components
    # 3.2) Create sequences for training and testing (four component)
    X_train, y_train = get_dataset_four_components(df_train, WINDOW, STRIDE)
    X_valid, y_valid = get_dataset_four_components(df_valid, WINDOW, STRIDE)

    # 4.2) Create an LSTM model
    model_2 = LSTM.get_lstm(X_train.shape[1:], n_outputs=4)
    
    # 5.2) Train the model on the data
    model_2.fit(X_train, y_train, epochs=EPOCHS, batch_size=BATCH_SIZE, validation_data=(X_valid, y_valid), verbose=VERBOSE)

    # 6.2) Check the performance of the model
    y_pred  = model_2.predict(X_valid)
    y_pred = y_pred.round()

    LSTM.get_stat_multilabel(y_valid, y_pred, SAVE_PATH)

   
