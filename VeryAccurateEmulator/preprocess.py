import numpy as np


def preproc(signal: np.ndarray, signal_train: np.ndarray) -> np.ndarray:
    """
    Preprocess all the signals in a dataset.

    Parameters
    ----------
    signal : np.ndarray
        Array of signals to preprocess.
    signal_train : np.ndarray
        Array of the training set signals.

    Returns
    -------
    proc_signal : np.ndarray
        The preprocessed signals.

    """
    proc_signal = signal.copy()
    proc_signal -= np.mean(signal_train, axis=0)  # subtract mean
    proc_signal /= np.std(signal_train)  # divide by standard deviation
    return proc_signal


def unpreproc(signal: np.ndarray, signal_train: np.ndarray) -> np.ndarray:
    """
    Inverse of preproc function.

    Parameters
    ----------
    signal : np.ndarray
        Array of preprocesed signals to unpreprocess.
    signal_train : np.ndarray
        Array of the training set signals used for preprocessing.

    Returns
    --------
    unproc_signal : np.ndarray
        Array of the unpreprocessed signals.

    """
    unproc_signal = signal * np.std(signal_train)
    unproc_signal += np.mean(signal_train, axis=0)
    return unproc_signal


def par_transform(parameters: np.ndarray, params_train: np.ndarray
    ) ->np.ndarray:
    """
    Preprocess a set of parameters the same way that the training
    set parameters are processed:
    that is, take log of first three columns and apply a linear map that makes
    all the training set parameters be in the range [-1, 1]. Note that this
    map will not send other sets of parameters to [-1, 1].

    Parameters
    ----------
    parameters : np.ndarray
        Array of parameters.
    params_train : np.ndarray
        The parameters used to train the model.

    Returns
    -------
    newparams : np.ndarray
        The processed parameters.
    """
    # Make a copy to avoid modifying the original
    newparams = parameters.copy()
    
    # Take log of first three columns
    newparams[:, :3] = np.log(newparams[:, :3])
    
    # Apply log to training parameters to get the range
    log_params_train = params_train.copy()
    log_params_train[:, :3] = np.log(log_params_train[:, :3])
    
    # Find min and max for each of the first 3 columns in training set
    min_vals = np.min(log_params_train[:, :3], axis=0)
    max_vals = np.max(log_params_train[:, :3], axis=0)
    
    # Apply linear transformation to map training range to [-1, 1]
    # Formula: 2 * (x - min) / (max - min) - 1
    for i in range(3):
        if max_vals[i] != min_vals[i]:  # Avoid division by zero
            newparams[:, i] = 2 * (newparams[:, i] - min_vals[i]) / (max_vals[i] - min_vals[i]) - 1
        else:
            newparams[:, i] = 0  # If min == max, set to 0 (middle of [-1, 1])
    
    return newparams
