"""
File: neural_network.py
Description: Defines the pytorch classes for a fully connected network, a residual block and a residual convolutional network (used for Complex_CNN)
Author: André Fontanez Bravo
"""

import numpy as np
import torch.nn.functional as F
import torch
from torch import nn

import config

# NN of variable size
class NeuralNetwork(nn.Module):
    def __init__(self, bay_size, hidden_architecture, learning_rate, optimizer='adam'):
        '''
        Args:
            bay_size: tuple with the number of stacks and the number of tiers (e.g. (4, 5))
            architecture: list with hidden layer sizes (e.g. [64, 32, 16])
        '''
        super().__init__()

        list_layers = []
        list_layers.append(nn.Linear(in_features=bay_size[0]*bay_size[1], out_features=hidden_architecture[0]))
        for i in range(len(hidden_architecture)-1):
            list_layers.append(nn.Linear(in_features=hidden_architecture[i], out_features=hidden_architecture[i+1]))

        self.linears = nn.ModuleList(list_layers)
        self.output_layer = nn.Linear(in_features=hidden_architecture[-1], out_features=2*bay_size[0])

        if optimizer == 'sgd':
            self.optimizer = torch.optim.SGD(self.parameters(), lr=learning_rate)
        elif optimizer == 'adam':
            self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)

    def forward(self, x):
        for i, layer in enumerate(self.linears):
            x = torch.relu(layer(x))
        x = self.output_layer(x)
        return x
    
    def fit(self, X, y, device, y_hat=None, n_epochs=1, loss_function='huber'):
        '''
        Given inputs, actual outputs, and expected outputs, computes the loss function and performs an optimization step on the network's parameters
        Args:
            X: minibatch of inputs (flattened observations)
            y_hat: minibatch of actual outputs
            y: minibatch of expected outputs (q-values for the input observations)
        '''

        X = torch.from_numpy(np.array(X)).to(device, dtype=torch.float)
        y = torch.stack(y, dim=0).to(device)

        if loss_function == 'huber':
            criterion = nn.HuberLoss()
        elif loss_function == 'mse':
            criterion = nn.MSELoss()
        self.optimizer.zero_grad()

        for epoch in range(n_epochs):
            if y_hat is None:
                # If the network outputs are not given, perform a forward pass
                y_hat = self(X) 

            loss = criterion(y_hat, y)
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad()

        # Return information about learning
        info = {
            'loss': loss.item()
        }
        return info

class ResidualBlock(nn.Module):
    def __init__(self, input_channels, output_channels, kernel_size=3, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(input_channels, output_channels, kernel_size, stride=stride, padding=0, bias=False)
        # Bias is supposedly redundant if BatchNorm is applied
        self.batchNorm1 = nn.BatchNorm2d(output_channels)
        self.conv2 = nn.Conv2d(output_channels, output_channels, kernel_size, stride=stride, padding=0, bias=False)
        self.batchNorm2 = nn.BatchNorm2d(output_channels)

        # If necessary, the shortcut adjusts the input's dimensions 
        if (stride != 1) or (input_channels != output_channels):
            self.shortcut = nn.Sequential(
                nn.Conv2d(input_channels, output_channels, kernel_size=1, stride=stride, padding=0, bias=False), 
                nn.BatchNorm2d(output_channels)
            )
        else:
            self.shortcut = nn.Sequential()

    def forward(self, x):
        """
        Args:
            x (torch.tensor): batch of bay observations
                x.shape = [batch_size, n_channels=1, bay_size[0], bay_size[1]]
        """

        output = self._custom_pad(x, value=-1.0)
        output = self.conv1(output)
        output = F.relu(self.batchNorm1(output))

        output = self._custom_pad(output, value=-1.0)
        output = self.conv2(output)
        output = self.batchNorm2(output)
        output += self.shortcut(x) # Residual connection
        output = F.relu(output)

        # At this point, output.shape[-2:] should be equal to env.size
        return output

    def _custom_pad(self, x, value: float):  
        '''Pads a 2d input with custom values, adding 1 row/column in all 4 directions'''
        return F.pad(x, (1, 1, 1, 1), mode='constant', value=value)

class ResCNN(nn.Module):
    def __init__(self, bay_size, res_blocks, fc_architecture, learning_rate, optimizer='adam'):
        '''
        Args:
            res_blocks (list): for each residual block, contains a tuple with (output_channels, kernel_size, stride)
            fc_architecture (list): defines the fully connected layers that come after the residual blocks
        '''
        super().__init__()

        self.res_blocks = []
        for i, res_block in enumerate(res_blocks):
            if i == 0:
                # For the first residual block, input channels is always 1
                input_channels = 1
            else:
                # For the remaining blocks, the number of input channels is the number of output channels of the previous block
                input_channels = res_blocks[i-1][0]
            self.res_blocks.append(ResidualBlock(input_channels=input_channels, 
                                                 output_channels=res_block[0], 
                                                 kernel_size=res_block[1], 
                                                 stride=res_block[2]))
        
        self.res_blocks = nn.ModuleList(self.res_blocks)
        self.flattened_size = self._calculate_fc_input_size(input_shape=bay_size)

        # Fully connected (fc) layers
        fc_layers = []
        fc_layers.append(nn.Linear(in_features=self.flattened_size, out_features=fc_architecture[0]))
        fc_layers.append(nn.ReLU())
        for i in range(len(fc_architecture) - 1):
            fc_layers.append(nn.Linear(in_features=fc_architecture[i], out_features=fc_architecture[i+1]))
            fc_layers.append(nn.ReLU())
        fc_layers.append(nn.Linear(in_features=fc_architecture[-1], out_features=2*bay_size[0]))
        self.fc_layers = nn.Sequential(*fc_layers)

        if optimizer == 'sgd':
            self.optimizer = torch.optim.SGD(self.parameters(), lr=learning_rate)
        elif optimizer == 'adam':
            self.optimizer = torch.optim.Adam(self.parameters(), lr=learning_rate)
        
    def forward(self, x):
        for res_block in self.res_blocks:
            x = res_block(x)
        # At this point, x.shape[-2:] should be equal to env.size
        output = x.flatten(start_dim=1) # Flatten the output for the fc layers
        output = self.fc_layers(output)
        return output
    
    def _calculate_fc_input_size(self, input_shape):
        '''Calculates the shape of the output from the convolutional layers to the fully connected ones by passing a dummy input through the former'''
        dummy_input = torch.zeros(1, 1, *input_shape)
        for res_block in self.res_blocks:
            dummy_input = res_block(dummy_input)
        return dummy_input.flatten().shape[0]
        
    def fit(self, X, y, device, y_hat=None, n_epochs=1, loss_function='huber'):
        '''
        Given inputs, actual outputs, and expected outputs, computes the loss function and performs an optimization step on the network's parameters
        X (list): minibatch of inputs (observations)
            X.shape = [batch_size, bay_size[0], bay_size[1]]
        y (list of tensors): minibatch of expected outputs (q-values for the input observations)
        y_hat (torch.tensor): minibatch of outputs from the main/online model
        '''

        X = torch.Tensor(X).to(device, dtype=torch.float)
        y = torch.stack(y, dim=0).to(device)

        if loss_function == 'huber':
            criterion = nn.HuberLoss()
        elif loss_function == 'mse':
            criterion = nn.MSELoss()

        self.optimizer.zero_grad()

        for epoch in range(n_epochs):
            if y_hat is None:
                # If the network outputs are not given, perform a forward pass
                # We have to preprocess X the same way as in DDQNAgent.prepare_inputs()
                y_hat = self(torch.tensor(X).to(self.device, dtype=torch.float32).unsqueeze(1))

            loss = criterion(y_hat, y)
            loss.backward()


            self.optimizer.step()
            self.optimizer.zero_grad()

        # Return information about learning
        info = {
            'loss': loss.item()
        }
        return info
