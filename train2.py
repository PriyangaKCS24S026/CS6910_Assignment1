import numpy as np
import matplotlib.pyplot as plt
from keras.datasets import fashion_mnist
from feedForwardNeuralNetnew import NeuralNetwork
import wandb
import os

#np.random.seed(103)



#os.environ["WANDB_MODE"] = "offline"

(X_train, Y_train), (X_test, Y_test) = fashion_mnist.load_data()


config_defaults = dict(
        max_epochs=10,
        num_hidden_layers=3,
        num_hidden_neurons=128,
        weight_decay=0,
        learning_rate=1e-3,
        optimizer="NADAM",
        batch_size=32,
        activation="SIGMOID",
        initialization="XAVIER",
        loss="CSE",
    )

total_train=X_train.shape[0]
train_idx = int(0.9*total_train)
val_idx = int(0.1 * total_train)

#np.random.shuffle(X_train)

train_X = X_train[:train_idx,:]
train_Y = Y_train[:train_idx]

val_X = X_train[train_idx:, :]
val_Y = Y_train[train_idx:]    

# sweep_config = {
# 	"name" : "Bayesian Sweep",
# 	"method" : "bayes",
# 	"metric" : {
# 		"name" : "validation_accuracy",
# 		"goal" : "maximize"
# 	},
# 	"parameters":{
# 		"max_epochs":{
# 			"values" : [5,10]
# 		},
# 		"num_hidden_layers":{
# 			"values" : [3,4,5]
# 		},
# 		"num_hidden_neurons":{
# 			"values" : [32,64,128]
# 		},
# 		"initialization" : {
# 			"values" : ["RANDOM","XAVIER"]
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
# 			"values" : [16, 32, 64]
# 		},
# 		"optimizer" : {
# 			"values" : ["MGD","NAG","ADAM","SGD","RMSProp","NADAM"]
# 		}

# 	}
# }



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

sweep_id = wandb.sweep(sweep_config3,project='CS6910_Assignment_1')
def traindata():
	wandb.init(config = config_defaults)

	wandb.run.name = "hl_" + str(wandb.config.num_hidden_layers) + "_hn_" + str(wandb.config.num_hidden_neurons) + "_opt_" + wandb.config.optimizer + "_ac_" + wandb.config.activation + "_lr_" + str(wandb.config.learning_rate) + "_bs_"+str(wandb.config.batch_size) + "_initval_" + wandb.config.initialization + "_ep_"+ str(wandb.config.max_epochs)+ "_wd_" + str(wandb.config.weight_decay) 
	CONFIG = wandb.config
	NN_obj = NeuralNetwork(num_hidden_layers=wandb.config.num_hidden_layers,num_hidden_neurons=wandb.config.num_hidden_neurons,X_train=train_X,Y_train=train_Y,X_val=val_X,Y_val=val_Y,optimizer=wandb.config.optimizer,batch_size=wandb.config.batch_size,weight_decay=wandb.config.weight_decay,learning_rate=wandb.config.learning_rate,max_epochs=wandb.config.max_epochs,activation=wandb.config.activation,initialization=wandb.config.initialization,loss='CSE')
	NN_obj.optimizer(NN_obj.max_epochs,NN_obj.total_train,NN_obj.learning_rate,NN_obj.batch_size)
#train()
wandb.agent(sweep_id,traindata,count=12)
wandb.finish()