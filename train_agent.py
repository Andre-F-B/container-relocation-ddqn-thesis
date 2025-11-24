"""
File: train_agent.py
Description: Defines the function that trains an agent for a given bay size
Author: André Fontanez Bravo
Created: 2024-12-09
Dependencies: 
"""

import os
import torch
from torch.utils.tensorboard import SummaryWriter
from pathlib import Path
from tqdm import tqdm

import config
from validation import test_agent


def train_agent(agent, 
                bay, 
                epsilon_decay=config.EPSILON_DECAY, 
                min_epsilon=config.MIN_EPSILON, 
                fit_model_every=config.FIT_MODEL_EVERY, 
                n_episodes=config.N_EPISODES, 
                save_model_every=config.SAVE_MODEL_EVERY, 
                min_replay_buffer_size=config.MIN_REPLAY_BUFFER_SIZE, 
                minibatch_size=config.MINIBATCH_SIZE, 
                update_target_every=config.UPDATE_TARGET_EVERY, 
                experiment_folder=None, 
                bo_trial_index=-1, 
                model_folder=None, 
                loss_function=config.LOSS_FUNCTION, 
                seed=None):
    '''Trains the agent, returns the trained agent, as well as info on the best model'''

    # Set up the logs for Tensorboard
    if experiment_folder:
        trial_folder = Path(experiment_folder, f'BO_trial_{bo_trial_index}')
        if not os.path.isdir(trial_folder):
            trial_folder.mkdir(parents=True, exist_ok=False)
        writer = SummaryWriter(log_dir=trial_folder) # logs Tensorboard data
        model_folder = trial_folder
    else:
        model_folder = config.MODEL_FOLDER
        if not os.path.isdir(model_folder):
            model_folder.mkdir(parents=True, exist_ok=False)
        writer = SummaryWriter(log_dir=model_folder) # logs Tensorboard data
        
    best_model = {
        'avg_relocations': 0,
        # 'loss': None, 
        'n_episodes': None
    }

    fit_counter = 1

    if seed:
        torch.manual_seed(seed)

    # Loop over episodes
    for episode in tqdm(range(1, n_episodes+1), ascii=False, unit='episode'):
        step = 1
        current_obs = bay.reset() 
        done = False # indicates whether the episode is finished (empty bay)

        # Loop over the steps of an episode
        while not done:
            action = agent.epsilon_greedy_policy(bay)
            next_obs, reward, done, _ = bay.step(action)            
            agent.update_replay_buffer((current_obs, action, reward, next_obs, done))

            if fit_counter % fit_model_every == 0:
                # Update the main/online parameters
                info = agent.train(env=bay, 
                                   min_replay_buffer_size=min_replay_buffer_size, 
                                   minibatch_size=minibatch_size, 
                                   loss_function=loss_function)
                if info:
                    # If the replay buffer is big enough, the model will be trained and info will be returned
                    # Otherwise, info == None and this is skipped
                    writer.add_scalar("Loss/train", info['loss'], episode)
                    writer.flush()
                fit_counter = 0

            current_obs = next_obs

            step += 1
            fit_counter += 1

        if episode % save_model_every == 0:
            # Save model
            script_model = torch.jit.script(agent.model_target)
            script_model.save(Path(model_folder, f'model_ep{episode}.pt'))

            # Testing the model on the validation set (CM dataset)
            df_results = test_agent(h=bay.size[1]-2, m=bay.size[0], model=agent.model_target)
            avg_relocations = df_results['n_relocations'].mean()
            writer.add_scalar("avg_relocations", avg_relocations, episode)
            writer.flush()

            if (avg_relocations < best_model['avg_relocations']) or (best_model['avg_relocations'] == 0):
                # Current model is better than the best model and becomes the new best model
                best_model = {
                    'avg_relocations': avg_relocations,
                    'n_episodes': episode
                }

        agent.target_update_counter += 1
        if agent.target_update_counter > update_target_every:
            # Update the target parameters (copy from main)
            agent.model_target.load_state_dict(agent.model_main.state_dict())
            agent.target_update_counter = 0

        # Decay epsilon
        if agent.epsilon > min_epsilon:
            agent.epsilon *= epsilon_decay
            agent.epsilon = max(min_epsilon, agent.epsilon)

    writer.close()
    return agent, best_model
