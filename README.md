# CS6910_Assignment_1

Question:1
The code for the question 1 can be found in question1.py and can be run using the command python3 question1.py

Question:2
The forward propagation process is implemented in question2.py and the number of hidden neurons and hidden layers can be changed while creating the object of the class.The forward propagation is implemented in the function forward_propagation(..).

Question:3,4,5,6
Backward propagation and other optimizers are implemented in feedForwardNeuralNetnew.py class and can be trained with sweep functionality using train2.py file.It can be run using the command python3 train2.py.The default sweep configurations used are given in variables sweep_config1,sweep_config2 and sweep_config3.
This code takes care of automatic wandb logging and training with the configuration mentioned.

Consolidated code with testing:

The python file feedForwardNeuralNet.py is the consolidated file that can be run with the arguments given in the code specification of wandb report.
train.py file accepts arguments mentioned in the code specification section of wandb assignment questions and the default parameters are set with the values that gives best accuracy for the model trained.This code also does testing along with training for the best model.

Run using the command : python3 train.py for runs with default parameters.


