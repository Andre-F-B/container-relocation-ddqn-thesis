"""
File: ddqn_agent.py
Description: Defines the class for the DDQN agent, with all of its necessary components
Author: André Fontanez Bravo
"""

import torch
import numpy as np

import config
from neural_network import NeuralNetwork, ResCNN
from replay_buffer import ReplayBufferDS
from utils import clean_invalid, get_bay_state_from_obs

class DDQNAgent:

    def __init__(self, 
                 env, 
                 hidden_architecture=config.HIDDEN_ARCHITECTURE, 
                 epsilon=config.EPSILON_0, 
                 replay_buffer_size=config.REPLAY_BUFFER_SIZE, 
                 learning_rate=config.LEARNING_RATE,  
                 discount_factor=config.DISCOUNT_FACTOR, 
                 network_type=config.NETWORK_TYPE, 
                 fc_architecture=config.FC_ARCHITECTURE, 
                 res_blocks=config.RES_BLOCKS, 
                 optimizer=config.OPTIMIZER, 
                 device=config.DEVICE, 
                 model_main=None):

        self.network_type = network_type
        self.learning_rate = learning_rate

        self.initialize_networks(env, 
                                 model_main=model_main, 
                                 hidden_architecture=hidden_architecture, 
                                 fc_architecture=fc_architecture, 
                                 res_blocks=res_blocks, 
                                 optimizer=optimizer)
        
        self.device = device
        self.model_main.to(self.device)
        self.model_target.to(self.device)

        self.target_update_counter = 0
        self.epsilon = epsilon
        self.discount_factor = discount_factor
        # The replay buffer is a memory of past transitions
        self.replay_buffer = ReplayBufferDS(max_size=replay_buffer_size)

    def initialize_networks(self, env, model_main, hidden_architecture, fc_architecture, res_blocks, optimizer):
        '''Initializes the network based on the type and architecture given'''
        if self.network_type == 'fc':
            self.model_target = NeuralNetwork(bay_size=env.size, 
                                              hidden_architecture=hidden_architecture, 
                                              learning_rate=self.learning_rate, 
                                              optimizer=optimizer)
            if model_main == None:
                # No initial model is given - start training from scratch
                self.model_main = NeuralNetwork(bay_size=env.size, 
                                                hidden_architecture=hidden_architecture, 
                                                learning_rate=self.learning_rate, 
                                                optimizer=optimizer)
                self.model_target.load_state_dict(self.model_main.state_dict())
            else:
                # Keep training the network that was given
                self.model_main = model_main
                self.model_target.load_state_dict(self.model_main.state_dict())

        elif self.network_type == 'res_cnn':
            self.model_target = ResCNN(bay_size=env.size, 
                                       res_blocks=res_blocks, 
                                       fc_architecture=fc_architecture, 
                                       learning_rate=self.learning_rate, 
                                       optimizer=optimizer) 
                                    #    batch_norm=config.BATCH_NORM)
            if model_main == None:
                # No initial model is given - start training from scratch
                self.model_main = ResCNN(bay_size=env.size, 
                                           res_blocks=res_blocks, 
                                           fc_architecture=fc_architecture, 
                                           learning_rate=self.learning_rate, 
                                           optimizer=optimizer)
                self.model_target.load_state_dict(self.model_main.state_dict())
            else:
                # Keep training the network that was given
                self.model_main = model_main
                self.model_target.load_state_dict(self.model_main.state_dict())

    def update_replay_buffer(self, transition):
        '''
        Args:
            transition (tuple): (current_obs, action, reward, next_obs, done)
                current_obs (list): list containing the observation of the bay's layout (with zeros)
                action (dict):
                reward (int):
                next_obs (list):
                done (boolean): whether the episode is finished or not
        '''

        self.replay_buffer.add(transition)

    def prepare_inputs(self, list_obs):
        """
        Preprocess a batch of observations before giving it to the neural networks as input
        Args:
            list_obs (list): list of observations, each observation consisting of [bay_obs, container_target]
        """

        if self.network_type == 'fc':
            list_obs = torch.tensor(list_obs).to(self.device, dtype=torch.float32).flatten(start_dim=1)
            return list_obs
        
        elif self.network_type in ['cnn', 'res_cnn', 'simple_cnn']:
            # .unsqueeze(1) adds the channel dimension to the input tensor
            return torch.tensor(list_obs).to(self.device, dtype=torch.float32).unsqueeze(1)
    
    def get_qs(self, list_obs=None, model='main', no_grad=False):
        '''
        Computes the Q-value (for main or target) estimates for a batch of inputs
        Args:
            list_obs (list): contains a batch of observations (also lists)
        '''
        
        inputs = self.prepare_inputs(list_obs)

        if model == 'main':
            if no_grad:
                with torch.no_grad():
                    return self.model_main(inputs)
            else:
                return self.model_main(inputs)
        elif model == 'target':
            if no_grad:
                with torch.no_grad():
                    return self.model_target(inputs)
            else:
                return self.model_target(inputs)
        else:
            raise Exception()

    def epsilon_greedy_policy(self, env):
        '''Selects an action either randomly or by maximizing Q'''

        possible_actions = np.array(env.get_possible_actions())

        if np.random.random() < self.epsilon:
            indexes_allowed_actions = np.argwhere(possible_actions != None).flatten()
            # Take a random legal action
            index_action = np.random.choice(indexes_allowed_actions)
            return possible_actions[index_action]

        else:
            # Maximize Q-value only over the allowed actions
            indexes_invalid_actions = np.argwhere(possible_actions == None).flatten() 

            # agent.get_qs() takes a batch of inputs and outputs a batch of qs
            # That's why we put the observation inside of a list and get just the first element of the output
            q_t = self.get_qs([env._get_obs()], model='main', no_grad=True)[0]
            q_t = clean_invalid(q_t, indexes_invalid_actions)
            return possible_actions[q_t.argmax()]

    def train(self, 
              env, 
              min_replay_buffer_size=config.MIN_REPLAY_BUFFER_SIZE, 
              minibatch_size=config.MINIBATCH_SIZE, 
              loss_function=config.LOSS_FUNCTION):
        '''Selects a minibatch from the replay buffer, builds the training dataset and trains the model for 1 epoch'''
        
        if len(self.replay_buffer) < min_replay_buffer_size:
            # Replay buffer is still too small to create a mini batch for training
            return
        
        # Sample some of the transitions from the replay buffer to update the main NN
        minibatch = self.replay_buffer.get_minibatch(minibatch_size)

        # Get all current states and their qs from the chosen minibatch
        # transition[0] is the current obs
        current_observations = [transition[0] for transition in minibatch]
        batch_current_qs = self.get_qs(current_observations, model='main') # This is the online model's output

        # Get all next states and their qs from the chosen minibatch
        # Next qs are Q_{target}(s_{t+1}), they will be used for bootstrapping
        # transition[3] is the next obs
        next_observations = [transition[3] for transition in minibatch]
        batch_next_qs_main = self.get_qs(next_observations, model='main', no_grad=True).detach()
        batch_next_qs_target = self.get_qs(next_observations, model='target', no_grad=True).detach()

        # Build the training set to update the main model
        y = []
        for index, transition in enumerate(minibatch):
            current_obs, action, reward, next_obs, done = transition

            # Calculating q_tilde, i.e. the target for the loss function, estimated using bootstrapping
            if not done:
                # Find out which actions are allowed at next_obs s_{t+1}
                possible_actions = np.array(env.get_possible_actions(bay_state=get_bay_state_from_obs(next_obs)))
                indexes_invalid_actions = np.argwhere(possible_actions == None).flatten()

                # Get the action that maximizes q_main over all valid actions
                next_action_index = clean_invalid(batch_next_qs_main[index], indexes_invalid_actions).argmax()

                # Get the q_target for the action that maximizes q_main, and estimate q_tilde with it
                max_next_q_target = batch_next_qs_target[index][next_action_index]
                q_tilde = reward + self.discount_factor * max_next_q_target
            else:
                q_tilde = reward

            # To build the expected output, replace the value of the selected action with the bootstrapped target q_tilde
            current_qs = batch_current_qs[index].detach().clone() # This builds the expected output (control loop target), so we remove its gradient (not taking the derivative of the expected output when taking the gradient of the loss function), and clone to be sure we're not changing y_hat
            current_qs[env.get_action_index(action)] = q_tilde

            y.append(current_qs)

        # Train the model
        # At this point, X is a list of np arrays and y is a list of torch tensors
        info = self.model_main.fit(X=current_observations, y=y, y_hat=batch_current_qs, n_epochs=1, loss_function=loss_function, device=self.device)

        return info

    def choose_action(self, env, print_qs=False):
        '''Chooses the best action to perform in the current state by maximizing the Q-value over the allowed actions'''

        possible_actions = np.array(env.get_possible_actions())
        indexes_invalid_actions = np.argwhere(possible_actions == None).flatten()

        # Maximize q only over the allowed actions
        q_t = self.get_qs([env._get_obs()], model='main', no_grad=True)[0]
        q_t = clean_invalid(q_t, indexes_invalid_actions)
        if print_qs:
            print(q_t)

        return possible_actions[q_t.argmax()]
