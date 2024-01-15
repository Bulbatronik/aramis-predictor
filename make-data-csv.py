import scipy.io as sio
import os
import numpy as np
from pathlib import Path
from data_preprocessing.utils import train_mat2csv


if __name__ == "__main__":
    BASE = Path(os.getcwd())
    train_mat = np.squeeze(sio.loadmat(BASE / "data/train.mat").get("Train_data"))
    train_mat2csv(train_mat, BASE)