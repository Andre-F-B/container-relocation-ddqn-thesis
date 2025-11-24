"""
File: validation.py
Description: Functions for testing the agent on the CM dataset
Author: André Fontanez Bravo
"""

import os
import numpy as np
import pandas as pd
from pathlib import Path

import config
from yard import BayEnv
from ddqn_agent import DDQNAgent

def read_Caserta_instance(instance_arrays):
    n_stacks, n_blocks = instance_arrays[0][0].split()
    n_stacks, n_blocks = int(n_stacks), int(n_blocks)
    stack_heights = []
    bay_state = []

    for row in instance_arrays[1:]:
        row_split = [int(i) for i in row[0].split()]
        stack_heights.append(row_split[0])
        bay_state.append(row_split[1:])

    bay_height = np.max(np.array(stack_heights)) + 2
    return n_stacks, bay_height, n_blocks, bay_state

def test_agent(h, m, model, model_name='', ds_path=config.DS_PATH):
    '''Given a layout size, tests an agent using Caserta et al.'s 40 layout instances
    parameters:
        h: number of tiers the containers are stacked in (i.e. not considering the 2 extra tiers)
        m: number of stacks in the bay
    Output: a 1-column pandas DataFrame with the number of relocations performed in each instance
    '''

    instance_paths = [file for file in os.listdir(ds_path) if file.startswith(f'data{h}-{m}-')]
    if len(instance_paths) != 40:
        print('Something went wrong when selecting the instances')
        return

    df_results = pd.DataFrame({
        'instance': instance_paths, 
        f'{model_name}n_relocations': np.full(shape=len(instance_paths), fill_value=-1)
    })
    df_results.set_index('instance', inplace=True)

    n_stacks = m
    bay_height = h + 2
    n_blocks = h*m

    # iterate over the instances
    bay = BayEnv(size=(n_stacks, bay_height), n_containers=n_blocks)
    agent = DDQNAgent(bay, model_main=model)
    for instance in instance_paths:
        instance_arrays = pd.read_csv(Path(ds_path, instance), header=None).to_numpy()
        _, _, _, bay_state = read_Caserta_instance(instance_arrays)

        bay.state = bay_state.copy()

        # Loop to solve the instance
        n_relocations = 0
        done = False
        while not done:
            action = agent.choose_action(bay)
            new_state, reward, done, _ = bay.step(action)

            # Update values
            if action['action_type'] == 0:
                # Relocation was performed
                n_relocations += 1
        df_results.loc[instance, f'{model_name}n_relocations'] = n_relocations

    # Make sure all -1 values were replaced in the number of relocations column
    assert (df_results[f'{model_name}n_relocations'] >= 0).all()
    
    return df_results
