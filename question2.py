import numpy as np
import scipy as sp
import wandb
from keras.datasets import fashion_mnist

class FeedForwardNeuralNetwork:

	def __init__ (self,X_train,Y_train,max_epochs,num_hidden_layers,num_hidden_neurons):

		self.total_classes=len(np.unique(Y_train))
		self.num_hidden_layers=num_hidden_layers
		self.num_hidden_neurons=num_hidden_neurons
		self.flatten_ip_feat_size=X_train.shape[1] * X_train.shape[2]
		self.total_train=X_train.shape[0]

		print("Num classes: ",self.total_classes)
		print("Num hidden layers: ",self.num_hidden_layers)
		print("Num hidden neurons: ",self.num_hidden_neurons)
		print("Total number of train samples: ",self.total_train)
		print("Number of features: ",self.flatten_ip_feat_size)

		#Layers
		self.layers = []
		self.layers.append(self.flatten_ip_feat_size)
		self.layers.extend(num_hidden_layers*[num_hidden_neurons])
		self.layers.append(self.total_classes)

		##Preparing input and output
		self.X_train_ip = X_train.reshape(X_train.shape[0], X_train.shape[1] * X_train.shape[2]).T
		self.X_train_ip = self.X_train_ip/255

		self.Y_train_ip = self.oneHotEncoder(Y_train)

		self.W,self.b=self.initializeNeuralNet(self.layers)

	def initializeNeuralNet(self,layers):
		W={}
		b={}
		for l in range(0, len(layers) - 1):
			W[str(l + 1)] = self.random_initializer(size=[layers[l + 1], layers[l]])
			b[str(l + 1)] = np.ones((layers[l + 1], 1))
			print("Layer "+str(l+1)+" W shape:"+str(W[str(l+1)].shape))
			print("Layer "+str(l+1)+" b shape:"+str(b[str(l+1)].shape))
		return W,b
	
	def oneHotEncoder(self,data):
		encoded_data = np.zeros((self.total_classes,data.shape[0]))
		for i in range(data.shape[0]):
			class_label=data[i]
			encoded_data[int(class_label)][i]=1.0
		return encoded_data

	def random_initializer(self,size):
		in_dim = size[0]
		out_dim = size[1]
		return np.random.normal(0,1,size=(in_dim,out_dim))

	def tanh_activation(self,x):
		return np.tanh(x)

	def softmax(self,x):
		return np.exp(x) / np.sum(np.exp(x))

	def forward_propagation(self,X_train):
		layers=self.layers
		h={}
		a={}
		h["0"]=X_train
		a["0"]=X_train
		for l in range(0,len(layers)-2):
			W=self.W[str(l+1)]
			b=self.b[str(l+1)]
			a[str(l+1)] = (W@h[str(l)]) + b
			h[str(l+1)] = self.tanh_activation(a[str(l+1)])
		W=self.W[str(len(layers)-1)]
		b=self.b[str(len(layers)-1)]
		a[str(len(layers)-1)]=(W@h[str(len(layers)-2)])+b
		yhat=self.softmax(a[str(len(layers)-1)])
		h[str(len(layers)-1)]=yhat
		return h,a,yhat


if __name__=="__main__":

	(trainX,trainY),(testX, testY)=fashion_mnist.load_data()
	FF=FeedForwardNeuralNetwork(trainX,trainY,10,3,32)
	h,a,yhat=FF.forward_propagation(FF.X_train_ip)
	print("Output probability distributions: ",yhat.shape)


