import numpy as np
import matplotlib.pyplot as plt
from keras.datasets import fashion_mnist
from keras.datasets import mnist
from feedForwardNeuralNet import NeuralNetwork
import wandb
import os
import argparse


parser = argparse.ArgumentParser()
parser.add_argument("--wandb_project", type=str, help="Project name", default = "CS6910_Assignment_1")
parser.add_argument("--wandb_entity",type=str,help="Entity name",default=False)
parser.add_argument("--dataset",type=str,help="Dataset name",default="fashion_mnist")
parser.add_argument("--epochs",type=int,help="Epochs",default=10)
parser.add_argument("--batch_size",type=int,help="Batch size",default=32)
parser.add_argument("--loss",type=str,help="Loss function",default="cross_entropy")
parser.add_argument("--optimizer",type=str,help="optimizer",default="nadam")
parser.add_argument("--learning_rate",type=float,help="learning_rate",default=1e-3)
parser.add_argument("--momentum",type=float,help="Momentum",default=0.5)
parser.add_argument("--beta",type=float,help="Beta",default=0.99)
parser.add_argument("--beta1",type=float,help="Beta1",default=0.9)
parser.add_argument("--beta2",type=float,help="Beta2",default=0.99)
parser.add_argument("--eps",type=float,help="Epsilon",default=1e-8)
parser.add_argument("--weight_decay",type=float,help="wd",default=0)
parser.add_argument("--weight_init",type=str,help="initialization",default="Xavier")
parser.add_argument("--num_layers",type=int,help="Layers",default=3)
parser.add_argument("--hidden_size",type=int,help="hidden neurons",default=128)
parser.add_argument("--activation",type=str,help="activation",default="tanh")


args = parser.parse_args()


#np.random.seed(103)



#os.environ["WANDB_MODE"] = "offline"

if args.dataset=="fashion_mnist":

	(X_train, Y_train), (X_test, Y_test) = fashion_mnist.load_data()
else:

	(X_train, Y_train), (X_test, Y_test) = mnist.load_data()

config_defaults=dict(
        max_epochs=args.epochs,
        num_hidden_layers=args.num_layers,
        num_hidden_neurons=args.hidden_size,
        weight_decay=args.weight_decay,
        learning_rate=args.learning_rate,
        optimizer=args.optimizer,
        batch_size=args.batch_size,
        activation=args.activation,
        initialization=args.weight_init,
        loss=args.loss,
    )

total_train=X_train.shape[0]
train_idx = int(0.9*total_train)
val_idx = int(0.1 * total_train)

train_X = X_train[:train_idx,:]
train_Y = Y_train[:train_idx]

val_X = X_train[train_idx:, :]
val_Y = Y_train[train_idx:]    

sweep_config1 = {
	"name" : "Random Sweep",
	"method" : "random",
	"metric" : {
		"name" : "validation_accuracy",
		"goal" : "maximize"
	},
	"parameters":{
		"max_epochs":{
			"values" : [10]
		},
		"num_hidden_layers":{
			"values" : [3,4,5]
		},
		"num_hidden_neurons":{
			"values" : [32,64,128]
		},
		"initialization" : {
			"values" : ["RANDOM","XAVIER"]
		},
		"learning_rate" : {
			"values" : [1e-3,1e-4]
		},
		"activation" : {
			"values" : ["SIGMOID","RELU","TANH"]
		},
		"weight_decay" :{
			"values" : [0, 0.0005, 0.5]
		},
		"batch_size" : {
			"values" : [32, 64]
		},
		"optimizer" : {
			"values" : ["MGD","NAG","ADAM","SGD","RMSProp","NADAM"]
		}

	}
}

sweep_config2 = {
	"name" : "Bayesian Sweep",
	"method" : "bayes",
	"metric" : {
		"name" : "validation_accuracy",
		"goal" : "maximize"
	},
	"parameters":{
		"max_epochs":{
			"values" : [10]
		},
		"num_hidden_layers":{
			"values" : [3,4]
		},
		"num_hidden_neurons":{
			"values" : [32,128]
		},
		"initialization" : {
			"values" : ["RANDOM","XAVIER"]
		},
		"learning_rate" : {
			"values" : [1e-3]
		},
		"activation" : {
			"values" : ["SIGMOID","RELU","TANH"]
		},
		"weight_decay" :{
			"values" : [0, 0.0005, 0.5]
		},
		"batch_size" : {
			"values" : [32]
		},
		"optimizer" : {
			"values" : ["ADAM","RMSProp","NADAM","MGD"]
		}

	}
}

sweep_config3 = {
	"name" : "grid Sweep",
	"method" : "grid",
	"metric" : {
		"name" : "validation_accuracy",
		"goal" : "maximize"
	},
	"parameters":{
		"max_epochs":{
			"values" : [10]
		},
		"num_hidden_layers":{
			"values" : [3]
		},
		"num_hidden_neurons":{
			"values" : [128]
		},
		"initialization" : {
			"values" : ["XAVIER"]
		},
		"learning_rate" : {
			"values" : [1e-3]
		},
		"activation" : {
			"values" : ["SIGMOID","TANH"]
		},
		"weight_decay" :{
			"values" : [0, 0.0005]
		},
		"batch_size" : {
			"values" : [32]
		},
		"optimizer" : {
			"values" : ["ADAM","NADAM","MGD"]
		}

	}
}

# sweep_config2 = {
# 	"name" : "Random Sweep",
# 	"method" : "random",
# 	"metric" : {
# 		"name" : "validation_accuracy",
# 		"goal" : "maximize"
# 	},
# 	"parameters":{
# 		"max_epochs":{
# 			"values" : [10]
# 		},
# 		"num_hidden_layers":{
# 			"values" : [3,4,5]
# 		},
# 		"num_hidden_neurons":{
# 			"values" : [64,128]
# 		},
# 		"initialization" : {
# 			"values" : ["XAVIER"]
# 		},
# 		"learning_rate" : {
# 			"values" : [1e-3,1e-4]
# 		},
# 		"activation" : {
# 			"values" : ["SIGMOID","RELU","TANH"]
# 		},
# 		"weight_decay" :{
# 			"values" : [0, 0.0005, 0.5]
# 		},
# 		"batch_size" : {
# 			"values" : [64]
# 		},
# 		"optimizer" : {
# 			"values" : ["MGD","NAG","ADAM","SGD","RMSProp","NADAM"]
# 		}

# 	}
# }

# sweep_config3 = {
# 	"name" : "Bayesian Sweep",
# 	"method" : "bayes",
# 	"metric" : {
# 		"name" : "validation_accuracy",
# 		"goal" : "maximize"
# 	},
# 	"parameters":{
# 		"max_epochs":{
# 			"values" : [10]
# 		},
# 		"num_hidden_layers":{
# 			"values" : [3,5]
# 		},
# 		"num_hidden_neurons":{
# 			"values" : [64,128]
# 		},
# 		"initialization" : {
# 			"values" : ["XAVIER"]
# 		},
# 		"learning_rate" : {
# 			"values" : [1e-3]
# 		},
# 		"activation" : {
# 			"values" : ["SIGMOID","RELU","TANH"]
# 		},
# 		"weight_decay" :{
# 			"values" : [0, 0.0005]
# 		},
# 		"batch_size" : {
# 			"values" : [64]
# 		},
# 		"optimizer" : {
# 			"values" : ["ADAM","NADAM"]
# 		}

# 	}
# }

# sweep_config4 = {
# 	"name" : "Bayesian Sweep",
# 	"method" : "bayes",
# 	"metric" : {
# 		"name" : "validation_accuracy",
# 		"goal" : "maximize"
# 	},
# 	"parameters":{
# 		"max_epochs":{
# 			"values" : [10]
# 		},
# 		"num_hidden_layers":{
# 			"values" : [3,4]
# 		},
# 		"num_hidden_neurons":{
# 			"values" : [32,64]
# 		},
# 		"initialization" : {
# 			"values" : ["XAVIER"]
# 		},
# 		"learning_rate" : {
# 			"values" : [1e-3,1e-4]
# 		},
# 		"activation" : {
# 			"values" : ["RELU","TANH"]
# 		},
# 		"weight_decay" :{
# 			"values" : [0]
# 		},
# 		"batch_size" : {
# 			"values" : [64]
# 		},
# 		"optimizer" : {
# 			"values" : ["ADAM","NADAM"]
# 		}

# 	}
# }

##Enable this for sweeping
#sweep_id = wandb.sweep(sweep_config3,project='CS6910_Assignment_1')
def traindata():
	wandb.init(config = config_defaults,project=args.wandb_project)
	wandb.run.name = "hl_" + str(wandb.config.num_hidden_layers) + "_hn_" + str(wandb.config.num_hidden_neurons) + "_opt_" + wandb.config.optimizer + "_ac_" + wandb.config.activation + "_lr_" + str(wandb.config.learning_rate) + "_bs_"+str(wandb.config.batch_size) + "_initval_" + wandb.config.initialization + "_ep_"+ str(wandb.config.max_epochs)+ "_wd_" + str(wandb.config.weight_decay) 
	CONFIG = wandb.config
	NN_obj = NeuralNetwork(num_hidden_layers=wandb.config.num_hidden_layers,num_hidden_neurons=wandb.config.num_hidden_neurons,X_train=train_X,Y_train=train_Y,X_val=val_X,Y_val=val_Y,optimizer=wandb.config.optimizer,batch_size=wandb.config.batch_size,weight_decay=wandb.config.weight_decay,learning_rate=wandb.config.learning_rate,max_epochs=wandb.config.max_epochs,activation=wandb.config.activation,initialization=wandb.config.initialization,loss=wandb.config.loss,X_test=X_test,Y_test=Y_test)
	NN_obj.optimizer(NN_obj.max_epochs,NN_obj.total_train,NN_obj.learning_rate,NN_obj.batch_size)
	print("Test accuracy:",NN_obj.test(X_test,Y_test))
##Enable this for sweeping
# wandb.agent(sweep_id,traindata,count=12)
# wandb.finish()
#for i in range(0,15):
traindata()