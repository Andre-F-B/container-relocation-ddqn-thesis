"""
File: main.py
Description: Given the configuration in config.py, runs the training process
Author: André Fontanez Bravo
"""

import cProfile
import time
from pathlib import Path
from datetime import datetime

import config
import utils
from yard import BayEnv
from ddqn_agent import DDQNAgent
from run_bayesopt import run_bayesopt
from train_agent import train_agent

if __name__ == '__main__':
    if config.PROFILER == True:
        if config.BAYESOPT == True:
            cProfile.run('run_bayesopt()', Path(config.EXPERIMENT_FOLDER, 'profiling_results.prof'))
        
        elif config.BAYESOPT == False:
            startdate = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
            start_time = time.time()

            bay = BayEnv()
            agent = DDQNAgent(bay)
            train_agent(agent=agent, bay=bay)

            enddate = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
            end_time = time.time()
            duration = end_time - start_time
            utils.write_experiment_txt(filepath=Path(config.MODEL_FOLDER, f'{config.MODEL_NAME}-settings.txt'), 
                                       dict_include_in_txt=config.MODEL_DICT_INCLUDE_IN_TXT, 
                                       start=startdate, 
                                       end=enddate, 
                                       duration=duration, 
                                       n_trials=1)
        
        else:
            raise Exception()

    else:
        if config.BAYESOPT == True:
            run_bayesopt()
        
        elif config.BAYESOPT == False:
            startdate = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
            start_time = time.time()

            bay = BayEnv()
            agent = DDQNAgent(bay)
            train_agent(agent=agent, bay=bay)

            enddate = datetime.today().strftime('%Y-%m-%d %H:%M:%S')
            end_time = time.time()
            duration = end_time - start_time
            utils.write_experiment_txt(filepath=Path(config.MODEL_FOLDER, f'{config.MODEL_NAME}-settings.txt'), 
                                       dict_include_in_txt=config.MODEL_DICT_INCLUDE_IN_TXT, 
                                       start=startdate, 
                                       end=enddate, 
                                       duration=duration, 
                                       n_trials=1)
        
        else:
            raise Exception()