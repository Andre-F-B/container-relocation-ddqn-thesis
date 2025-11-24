"""
File: utils.py
Description: Defines useful functions utilized throughout the implementation
Author: André Fontanez Bravo
"""

import numpy as np
from pathlib import Path

import config

def clean_invalid(array, invalid_indexes): 
    '''Sets the q values of non-valid indexes to (array_minimum - 1), so that an invalid action is not picked up by max or argmax
    Inputs:
        array (torch.tensor)
        valid_indexes (np.array)
    '''

    array[invalid_indexes] = array.min() - 1
    return array

def get_bay_state_from_obs(bay_obs):
    '''Given an observation, returns the corresponding state'''

    bay_state = []
    for stack in bay_obs:
        bay_state.append([container for container in stack if container != 0])
    return bay_state

def write_experiment_txt(filepath, dict_include_in_txt, start, end, duration, n_trials=1):
    '''Creates a txt file and registers the settings of the training process or experiment'''

    # open(mode='a') creates the file if it does not exist, or opens it and appends to the end of it if it already exists
    f = open(filepath, mode='a')
    f.write('\n')
    f.write(f'Start: {start}\n')
    f.write(f'End: {end}\n')
    f.write(f'Duration (s): {duration}\n')
    f.write(f'Number of trials: {n_trials}\n')
    f.write('\n')

    f.write(f'Network type: {config.NETWORK_TYPE}\n')
    if config.NETWORK_TYPE == 'fc':
        f.write(f'Hidden architecture: {config.HIDDEN_ARCHITECTURE}\n')
    elif config.NETWORK_TYPE in ['hybrid_cnn', 'cnn']:
        f.write(f'CNN architecture: {config.CNN_ARCHITECTURE}\n')
        f.write(f'FC architecture: {config.FC_ARCHITECTURE}\n')

    f.write('\n') 
    for key, value in dict_include_in_txt.items():
        try:
            f.write(f'{key}={str(value)}\n')
        except:
            continue
    f.write('\n')
    f.write('='*80)
    f.close()