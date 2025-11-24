"""
File: run_bayesopt.py
Description: Defines the loop to be used in the Bayesian Optimization
Author: André Fontanez Bravo
"""

import time
from datetime import datetime
from pathlib import Path
from ax.service.ax_client import AxClient, ObjectiveProperties

import config
from yard import BayEnv
from ddqn_agent import DDQNAgent
from train_agent import train_agent
from utils import write_experiment_txt

def run_bayesopt(experiment_json_path=config.EXPERIMENT_JSON_PATH, 
                 bay_size=config.BAY_SIZE, 
                 n_containers=config.N_CONTAINERS, 
                 parameters=config.BAYESOPT_PARAMETERS, 
                 n_trials=config.N_TRIALS, 
                 experiment_folder=config.EXPERIMENT_FOLDER, 
                 experiment_name=config.EXPERIMENT_NAME, 
                 dict_include_in_txt=config.DICT_INCLUDE_IN_TXT, 
                 seed=config.RANDOM_SEED):
    
    startdate = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    start_time = time.time()
    if not experiment_json_path:
        # Set up a new experiment
        ax_client = AxClient()
        ax_client.create_experiment(
            name='', 
            parameters=parameters, 
            objectives={'caserta_score':ObjectiveProperties(minimize=True)}
        )
        ax_client.add_tracking_metrics(metric_names=['n_episodes_best_model'])
    else:
        # Load up a saved experiment
        ax_client = AxClient.load_from_json_file(filepath=experiment_json_path)

    bay = BayEnv(size=bay_size, n_containers=n_containers)
    optimization_loop(ax_client, bay=bay, experiment_folder=experiment_folder, n_trials=n_trials, seed=seed)

    enddate = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
    end_time = time.time()
    duration = end_time - start_time
    write_experiment_txt(filepath=Path(experiment_folder, f'{experiment_name}-settings.txt'), 
                         dict_include_in_txt=dict_include_in_txt, 
                         start=startdate, 
                         end=enddate, 
                         duration=duration, 
                         n_trials=n_trials)
    
    ax_client.save_to_json_file(filepath=Path(experiment_folder, f'{experiment_name}.json'))

def optimization_loop(ax_client, bay, experiment_folder, n_trials, seed):
    for i in range(n_trials):
        parameterization, trial_index = ax_client.get_next_trial()
        ax_client.complete_trial(trial_index=trial_index, raw_data=evaluate(bay=bay, 
                                                                            parameterization=parameterization, 
                                                                            experiment_folder=experiment_folder, 
                                                                            trial_index=trial_index, 
                                                                            seed=seed))  

def evaluate(bay, parameterization, experiment_folder, seed=None, trial_index=None):
    '''Evaluation step - Given the parameters, train the agent, test it and return the metrics'''

    initial_agent = DDQNAgent(bay, 
                              epsilon=parameterization['epsilon_0'], 
                              replay_buffer_size=parameterization['replay_buffer_size'], 
                              learning_rate=parameterization['learning_rate'], 
                              discount_factor=parameterization['discount_factor'])

    agent, best_model = train_agent(initial_agent, 
                                    bay, 
                                    epsilon_decay=parameterization['epsilon_decay'], 
                                    min_epsilon=parameterization['min_epsilon'], 
                                    fit_model_every=parameterization['fit_model_every'], 
                                    n_episodes=parameterization['n_episodes'], 
                                    save_model_every=parameterization['save_model_every'], 
                                    min_replay_buffer_size=parameterization['min_replay_buffer_size'], 
                                    minibatch_size=parameterization['minibatch_size'], 
                                    update_target_every=parameterization['update_target_every'], 
                                    experiment_folder=experiment_folder, 
                                    bo_trial_index=trial_index, 
                                    seed=seed)

    return {
        'caserta_score': best_model['avg_relocations'], 
        'n_episodes_best_model': best_model['n_episodes'] # answers the question "with how many episodes was the best model obtained?""
    }


if __name__ == '__main__':
    run_bayesopt()