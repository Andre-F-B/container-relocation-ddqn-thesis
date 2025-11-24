"""
File: replay_buffer.py
Description: Defines the replay buffer as a class that stores transitions
Author: André Fontanez Bravo
"""

import numpy as np
from collections import deque

import config

class ReplayBufferDS():
    def __init__(self, max_size=config.REPLAY_BUFFER_SIZE):
        self.buffer = deque(maxlen=max_size)
        self.max_size = max_size

    def add(self, transition):
        # Since the buffer is a deque, if the max size is exceeded, the oldest transition is removed before adding a new one
        self.buffer.append(transition)

    def __len__(self):
        return len(self.buffer)
    
    def __getitem__(self, idx):
        return self.buffer[idx]
    
    def get_minibatch(self, minibatch_size=32):

        # The replay buffer cannot be transformed into an np.array due to its inhomogeneous shape
        # Therefore, we can't apply np.random.choice directly, so we apply it to its indexes
        minibatch_indexes = np.random.choice(np.arange(start=0, stop=len(self.buffer)), size=minibatch_size, replace=False)
        minibatch = [self.buffer[i] for i in minibatch_indexes]
        return minibatch
        