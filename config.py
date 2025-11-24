"""
File: config.py
Description: Defines the parameters to be used when training an agent with main.py
Author: André Fontanez Bravo
"""

import torch
from pathlib import Path

# General settings
PROFILER = False         # Whether to run a profiler
BAYESOPT = True              # Whether to run bayesian optimization
DEVICE_NAME = 'cuda' if torch.cuda.is_available() else 'cpu'
DEVICE = torch.device(DEVICE_NAME) 
RANDOM_SEED = 0

# Environment settings
REWARD_RELOCATION = -1
REWARD_RETRIEVAL = 1
REWARD_ILLEGAL = -10  # In practice, illegal actions are never chosen, so this reward is never applied. This is a precaution in case something goes wrong
BAY_SIZE = (3, 5)     # (W, H)
N_CONTAINERS = 9     # N
STATE_REPRESENTATION = 'alternate' # 'alternate' (priorities are updated after every retrieval)

# Model architecture
NETWORK_TYPE = 'res_cnn' # 'fc' or 'res_cnn'
HIDDEN_ARCHITECTURE = [64, 64]   # For fully connected (fc) networks
FC_ARCHITECTURE = [64, 32]           # Fully connected layers after the residual blocks (only for ResCNNs)
RES_BLOCKS = [                           
    (10, 3, 1),                           # (output_channels, kernel_size, stride)
    (10, 3, 1)
]
OPTIMIZER = 'adam'               # 'adam' or 'sgd'
LOSS_FUNCTION = 'huber'          # 'huber' or 'mse'

# Bayesian Optimization settings (only relevant if BAYESOPT==True)
EXPERIMENT_NAME = 'BO_final_test_02'
if NETWORK_TYPE == 'fc':
    EXPERIMENT_FOLDER = Path(f'BayesOpt/{BAY_SIZE[0]}x{BAY_SIZE[1]}({N_CONTAINERS})-{HIDDEN_ARCHITECTURE}', EXPERIMENT_NAME)
elif NETWORK_TYPE == 'res_cnn':
    EXPERIMENT_FOLDER = Path(f'BayesOpt/{BAY_SIZE[0]}x{BAY_SIZE[1]}({N_CONTAINERS})-{NETWORK_TYPE}-{RES_BLOCKS}, {FC_ARCHITECTURE}', EXPERIMENT_NAME)

# Path to the .json of an Ax experiment to continue it, 
# If a new experiment should be create, set to None
EXPERIMENT_JSON_PATH = None       
N_TRIALS = 1
BAYESOPT_PARAMETERS = [            # Only matters if EXPERIMENT_JSON_PATH==None
    {
        'name': 'learning_rate', 
        'type': 'range', 
        'bounds': [1e-4, 0.15], 
        'value_type': 'float', # Optional, defaults to inference from type of "bounds" 
        'log_scale': True # Optional, defaults to False
    }, 
    {
        'name': 'discount_factor', 
        'type': 'range', 
        'bounds': [0.9, 1.0], 
        'value_type': 'float', 
        'log_scale': True
    }, 
    {
        'name': 'epsilon_decay', 
        'type': 'range', 
        'bounds': [0.95, 0.999999], 
        'value_type': 'float', 
        'log_scale': True
    }, 
    {
        'name': 'min_epsilon', 
        'type': 'range', 
        'bounds': [0.0, 0.2], 
        'value_type': 'float'
    }, 
    {
        'name': 'fit_model_every', 
        'type': 'range', 
        'bounds': [50, 100], # steps
        'value_type': 'int'
    }, 
    {
        'name': 'update_target_every', 
        'type': 'range', 
        'bounds': [3, 50], # episodes
        'value_type': 'int'
    }, 
    {
        'name': 'epsilon_0', 
        'type': 'fixed', 
        'value': 1, 
        'value_type': 'int'
    }, 
    {
        'name': 'replay_buffer_size', 
        'type': 'fixed', 
        'value': int(2e4), 
        'value_type': 'int'
    }, 
    {
        'name': 'min_replay_buffer_size', 
        'type': 'fixed', 
        'value': int(2000), 
        'value_type': 'int'
    }, 
    {
        'name': 'n_episodes', 
        'type': 'fixed', 
        'value': int(1e4), 
        'value_type': 'int'
    }, 
    {
        'name': 'save_model_every', 
        'type': 'fixed', 
        'value': int(2e3), 
        'value_type': 'int'
    }, 
    {
        'name': 'minibatch_size', 
        # 'type': 'choice', 
        'type': 'fixed', 
        # 'values': [32, 64],
        'value': 32, 
        'value_type': 'int', 
        'is_ordered': True
    }
]
DICT_INCLUDE_IN_TXT = {            # Information to register on the .txt for the experiment
    'bay_size': BAY_SIZE,
    'n_containers': N_CONTAINERS, 
    'device': DEVICE_NAME, 
    'experiment_name': EXPERIMENT_NAME, 
    'experiment_folder': EXPERIMENT_FOLDER, 
    'state_representation': STATE_REPRESENTATION, 
    'reward_relocation': REWARD_RELOCATION, 
    'reward_retrieval': REWARD_RETRIEVAL, 
    'reward_illegal': REWARD_ILLEGAL, 
    'seed': RANDOM_SEED, 
    'optimizer': OPTIMIZER, 
    'loss_function': LOSS_FUNCTION, 
    # 'BatchNorm': BATCH_NORM
}

# End of Bayesian Optimization settings

# Validation settings
DS_PATH = 'CRPTestcases_Caserta'

'''DDQN Agent settings, replay buffer settings and training settings are only relevant if BAYESOPT==False!!'''

# DDQN Agent settings
EPSILON_0 = 1                             # Initial epsilon to initialize the agent
LEARNING_RATE = 0.001
DISCOUNT_FACTOR = 0.97

# Replay buffer settings
REPLAY_BUFFER_SIZE = int(1e4)
MIN_REPLAY_BUFFER_SIZE = int(100)

# Training settings
N_EPISODES = int(5e3)
EPSILON_DECAY = 0.999
MIN_EPSILON = 1e-2
FIT_MODEL_EVERY = 50                       # Interval (steps) to fit the main network
UPDATE_TARGET_EVERY = 10                   # Interval (episodes) to update the target model
MINIBATCH_SIZE = 32
SAVE_MODEL_EVERY = 1000                      # Interval (episodes) to save the target model
MODEL_NAME = 'test_memory_leak_05'
if NETWORK_TYPE == 'fc':
    MODEL_FOLDER = Path(f'models/{BAY_SIZE[0]}x{BAY_SIZE[1]}({N_CONTAINERS})-{HIDDEN_ARCHITECTURE}', MODEL_NAME)
elif NETWORK_TYPE == 'res_cnn':
    MODEL_FOLDER = Path(f'models/{BAY_SIZE[0]}x{BAY_SIZE[1]}({N_CONTAINERS})-{NETWORK_TYPE}-{RES_BLOCKS}, {FC_ARCHITECTURE}', MODEL_NAME)

MODEL_DICT_INCLUDE_IN_TXT = {              # Information to register on the .txt for the training process             
    'bay_size': BAY_SIZE,
    'n_containers': N_CONTAINERS, 
    'device': DEVICE_NAME, 
    'experiment_name': EXPERIMENT_NAME, 
    'experiment_folder': EXPERIMENT_FOLDER, 
    'state_representation': STATE_REPRESENTATION, 
    'reward_relocation': REWARD_RELOCATION, 
    'reward_retrieval': REWARD_RETRIEVAL, 
    'reward_illegal': REWARD_ILLEGAL, 
    'n_episodes': N_EPISODES, 
    'espilon_0': EPSILON_0, 
    'replay_buffer_size': REPLAY_BUFFER_SIZE, 
    'min_replay_buffer_size': MIN_REPLAY_BUFFER_SIZE, 
    'minibatch_size': MINIBATCH_SIZE, 
    'save_model_every': SAVE_MODEL_EVERY, 
    'seed': RANDOM_SEED, 
    'learning_rate': LEARNING_RATE, 
    'discount_factor': DISCOUNT_FACTOR, 
    'epsilon_decay': EPSILON_DECAY, 
    'min_epsilon': MIN_EPSILON, 
    'fit_model_every': FIT_MODEL_EVERY, 
    'update_target_every': UPDATE_TARGET_EVERY, 
    'optimizer': OPTIMIZER, 
    'loss_function': LOSS_FUNCTION, 
    # 'BatchNorm': BATCH_NORM
}
