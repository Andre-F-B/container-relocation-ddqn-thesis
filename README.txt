Author: André Fontanez Bravo
E-mail: fbravo.andre@gmail.com; andrebravo@usp.br;
Master Thesis: A Double Deep Q-Learning Approach to the Container Relocation Problem
Submission date: 25.11.2025
Supervisor: Prof. Leonardo Junqueira
================================================================================

A list of requirements is provided in requirements.txt. Alternatively, the conda environment used can be directly recreated using environment.yml

To train an agent, simply run main.py. The file config.py allows you to set all the necessary parameters for training, such as bay size, number of containers, type of neural network, network architecture, hyperparameter search ranges for Bayesian Optimization, etc.

General observations:
- In the code, the online network is often referred to as main network