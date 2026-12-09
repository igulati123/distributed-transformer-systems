import numpy as np


def split_data(x_train, y_train, mp_size, dp_size, rank):
    if len(x_train) != len(y_train) or len(x_train) % dp_size:
        raise ValueError("Each replica needs an equal number of labeled samples")
    replica = rank // mp_size
    return np.split(x_train, dp_size)[replica], np.split(y_train, dp_size)[replica]
