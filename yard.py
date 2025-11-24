"""
File: yard.py
Description: Defines that class that models the bay environment
Author: André Fontanez Bravo
"""

import numpy as np
import gymnasium as gym

from matplotlib import pyplot as plt
from gymnasium import spaces

import config


class BayEnv(gym.Env):

    def __init__(self, 
                 size=config.BAY_SIZE, 
                 n_containers=config.N_CONTAINERS, 
                 reward_illegal=config.REWARD_ILLEGAL, 
                 reward_relocation=config.REWARD_RELOCATION, 
                 reward_retrieval=config.REWARD_RETRIEVAL, 
                 state_representation=config.STATE_REPRESENTATION):
        ''' 
        Args:
            size: (number of stacks, maximum tier)
            n_containers: number of containers in the yard at the start of the episode
            reward_illegal: reward obtained when an illegal move is performed
            reward_relocation: reward obtained when a container is relocated
            reward_retrieval: reward obtained when a container is (correctly) retrieved
            state_representation (str): 'alternate'
        '''    
        
        self.size = size
        self.n_containers = int(n_containers)

        # State: list of stacks; each stack is a list with the priority of the containers (from the bottom to the top)
        # e.g. [[5, 2], [], [3, 4, 1]]
        self.state = None

        self.reward_illegal = reward_illegal
        self.reward_relocation = reward_relocation
        self.reward_retrieval = reward_retrieval
        self.state_representation = state_representation
        
    def reset(self, seed=None, options=None):
        '''Randomly initializes (or reinitializes) the bay with containers'''
        
        priorities = np.arange(start=1, stop=self.n_containers + 1)
        np.random.shuffle(priorities)

        # Initialize empty stacks
        bay_state = [[] for _ in range(self.size[0])]

        # Randomly store the containers in the bay 
        for priority in priorities:
            placed = False
            while not placed:
                stack_index = np.random.randint(0, self.size[0])
                # If the stack is not full, place the container on top of it
                if len(bay_state[stack_index]) < self.size[1]:
                    bay_state[stack_index].append(priority)
                    placed = True

        self.state = bay_state

        return self._get_obs()
    
    def _get_obs(self):
        '''Get the current observation of the environment'''

        state = self.state.copy()

        # Standardize the shape of the bay_state array by adding zeros to each stack
        for stack_index, stack in enumerate(state):
            state[stack_index] = stack + ([0] * (self.size[1]-len(stack)))

        obs = state
        return obs

    def step(self, action):
        '''
        Given an action, checks if the action is legal and updates the environment accordingly

        The agent is coded so that it never takes an illegal action. For precaution, this function checks the action and let's the user know in case an illegal action was chosen. 
        Args:
            action (dict): {'action_type': 0 (relocation) or 1 (retrieval), 'stack_from': z1, 'stack_to': z2 (if applicable)}
        '''

        if action['action_type'] == 1: 
            # Retrieval
            stack_from = action['stack_from']
            if len(self.state[stack_from]) <= 0:
                print('CRP rule being violated: retrieving from an empty stack')
                reward = self.reward_illegal
                done = False

            elif self.state[stack_from][-1] != 1:
                # Top container is not the target
                print('CRP rule being violated: wrong container being retrieved')
                reward = self.reward_illegal
                done = False

            else:
                # Legal move: retrieve container
                self.state[stack_from].pop()
                reward = self.reward_retrieval
                done = self._check_done()

                if not done:
                    if self.state_representation == 'alternate':
                        self._update_priorities()
                    else:
                        raise Exception('State representation is incorrect')

        else: 
            # Relocation (action_type == 0)
            stack_from, stack_to = action['stack_from'], action['stack_to']

            if stack_from == stack_to:
                print('CRP rule being violated: relocation to the same stack')
                reward = self.reward_illegal
                done = False

            elif (len(self.state[stack_from]) <= 0) or (len(self.state[stack_to]) >= self.size[1]):
                print('CRP rule being violated: relocation from an empty stack or to a full stack')
                reward = self.reward_illegal
                done = False

            else:
                # Legal move: move container
                moved_container = self.state[stack_from].pop()
                self.state[stack_to].append(moved_container)
                reward = self.reward_relocation
                # you can't end by moving a container, so there is no need to check done
                done = False

        obs = self._get_obs()
        info = {}

        return obs, reward, done, info

    def _check_done(self):
        '''Checks if the current environment state is terminal (empty bay)'''

        for stack in self.state:
            if len(stack) > 0:
                return False
        return True

    def plot_state(self, figsize=None):
        """Generates an image to represent the current state of the environment.
        
        Args:
            figsize (tuple): tuple of size 2, passed to matplotlib's figsize argument
        """

        num_stacks, max_height = self.size
        
        if not figsize:
            figsize = self.size

        try:
            blocks = self.state.copy()
            container_target = 1
        except:
            print('State is not (correctly) generated. Try resetting the environment')
            return 

        fig, ax = plt.subplots(figsize=figsize)

        # Iterate over each container of each stack
        for i, stack in enumerate(blocks):
            for j, block in enumerate(stack):

                # Plot the block as a rectangle
                if block == container_target:
                    facecolor = 'red'
                else:
                    facecolor = 'skyblue'

                ax.add_patch(plt.Rectangle((i, j), 1, 1, fill=True, edgecolor='black', facecolor=facecolor))

                # Add the block number as text in the center of the rectangle
                ax.text(i + 0.5, j + 0.5, str(block), va='center', ha='center', fontsize=12, fontweight='bold')

        # Set limits and ticks
        ax.set_xlim(0, num_stacks)
        ax.set_ylim(0, max_height)
        ax.set_xticks(np.arange(num_stacks) + 0.5)
        ax.set_xticklabels([f'Stack {i}' for i in range(num_stacks)])
        ax.set_yticks(np.arange(max_height) + 0.5)
        ax.set_yticklabels([i for i in range(max_height)])

        ax.set_ylabel('Tiers')
        
        # Remove the axis spines for a cleaner look
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)

        plt.show()
    
    def construct_action(self, action_type, stack_from, stack_to=None):
        '''Given all information required for an action, builds the action dictionary'''
        return {'action_type': action_type, 'stack_from': stack_from, 'stack_to': stack_to}
    
    def get_possible_actions(self, bay_state=None, container_target=None):
        '''
        Returns a list of length 2*self.size[0] with all valid actions for the current state
            The first half corresponds to type 0 (relocations) and the second to type 1 (retrieval)
        '''

        if not bay_state:
            bay_state = self.state    
        if not container_target:
            container_target = 1

        possible_actions = [None] * 2 * self.size[0]

        # Find where the target container is
        for i, stack in enumerate(bay_state):
            if container_target in stack:
                stack_from = stack
                index_stack_from = i
                break

        if container_target == stack_from[-1]:
            # Target container is at the top of the stack and can be retrieved
            possible_actions[self.size[0] + index_stack_from] = self.construct_action(1, index_stack_from)

        else:
            # Target container is blocked
            for i, stack in enumerate(bay_state):
                if (i != index_stack_from) and len(stack) < self.size[1]:
                    # Move is legal - moving to a different stack that is not full
                    possible_actions[i] = self.construct_action(0, index_stack_from, stack_to=i)

        return possible_actions

    def get_action_index(self, action):
        '''
        action = {'action_type': 0 or 1, 'stack_from': z1, 'stack_to': z2 (if applicable)}
        '''

        if action['action_type'] == 0:
            return action['stack_to']
        elif action['action_type'] == 1:
            return self.size[0] + action['stack_from']
        else:
            print('Action is wrong')
            return None

    def _update_priorities(self):
        '''
        Used in the alternate state representation to update the container priorities after a retrieval
        '''

        if self.state_representation != 'alternate':
            raise Exception('Something went wrong with the new state representation')

        self.state = [[priority-1 for priority in stack] for stack in self.state]
