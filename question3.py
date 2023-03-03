import numpy as np
import scipy as sp
import wandb
import time

def relu(x):
    x[x<0]=0.001
    return x

def deriv_relu(x):
    x_der=np.ones(x.shape)
    x_der[x_der<=0]=0.001
    return x_der

def sigmoid(x):
    return 1/(1+np.exp(-x))

def deriv_sigmoid(x):
    return sigmoid(x)*(1-sigmoid(x))

def tanh(x):
    return np.tanh(x)

def deriv_tanh(x):
    return 1 - np.tanh(x) ** 2

def softmax(x):
    return np.exp(x) / np.sum(np.exp(x))

def deriv_softmax(x):
    y = softmax(x)
    mat = np.tile(y, y.shape[0])
    val = np.diag(y.reshape(-1,)) - (mat*mat.T)
    return val

def Xavier_initializer(size):
    in_dim = size[0]
    out_dim = size[1]
    xavier_stddev = np.sqrt(2 / (in_dim + out_dim))
    return np.random.normal(0, xavier_stddev, size=(in_dim, out_dim))


def random_initializer(size):
    in_dim = size[0]
    out_dim = size[1]
    return np.random.normal(0, 1, size=(in_dim, out_dim))

def crossEntrophyLoss(y,y_hat):
    cross_entrophy=[-y[i]*np.log(y_hat[i]) for i in range(len(y))]
    mean_cross_entrophy=np.mean(cross_entrophy)
    return mean_cross_entrophy


def deriv_crossEntrophyLoss(y,y_hat):
    return -(y-y_hat)


def accuracy(Y,Y_hat,total_train):
    count=0
    for i in range(total_train):
        y_label=np.argmax(Y[:,i])
        y_hat_label=np.argmax(Y_hat[:,i])
        if y_label==y_hat_label:
            count=count+1
    accuracy=count/total_train
    return accuracy

class NeuralNetwork:

    def __init__ (self,X_train,Y_train,X_val,Y_val,max_epochs,num_hidden_layers,num_hidden_neurons,weight_decay,learning_rate,optimizer,batch_size,initialization,activation,loss):
        
        self.num_classes = len(np.unique(Y_train))
        self.num_hidden_layers = num_hidden_layers
        self.num_hidden_neurons = num_hidden_neurons
        self.flatten_ip_feat_size = X_train.shape[1] * X_train.shape[2]
        self.total_train = X_train.shape[0]
        print("Num classes: ",self.num_classes)
        print("Num hidden layers: ",self.num_hidden_layers)
        print("Num hidden neurons: ",self.num_hidden_neurons)
        print("Total number of train samples: ",self.total_train)
        print("Number of features: ",self.flatten_ip_feat_size)

        #Layers size
        self.layers = []
        self.layers.append(self.flatten_ip_feat_size)
        self.layers.extend(num_hidden_layers*[num_hidden_neurons])
        self.layers.append(self.num_classes)

        print("Layers: ",self.layers)

        ##Preparing input and output
        self.X_train_ip = X_train.reshape(X_train.shape[0], X_train.shape[1] * X_train.shape[2]).T
        ##Normalization
        self.X_train_ip = self.X_train_ip/255

        self.X_val_ip=X_val.reshape(X_val.shape[0],X_val.shape[1]*X_val.shape[2]).T
        self.X_val_ip=self.X_val_ip/255

        print("Shape of X_train: ",self.X_train_ip.shape)

        self.Y_train_ip = self.oneHotEncoder(Y_train)
        self.Y_val_ip = self.oneHotEncoder(Y_val)

        print("Shape of Y_train: ",self.Y_train_ip.shape)

        self.loss_func = loss
        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        
        self.activations_map = {"SIGMOID": sigmoid, "TANH": tanh, "RELU": relu}
        self.deriv_activations_map = {"SIGMOID": deriv_sigmoid,"TANH": deriv_tanh,"RELU": deriv_relu}
        self.Initializer_map = {"RANDOM": random_initializer,"XAVIER": Xavier_initializer}
        
    
        self.activation = self.activations_map[activation]
        self.deriv_activation = self.deriv_activations_map[activation]
    
        self.initializer = self.Initializer_map[initialization]

        self.W,self.b=self.initializeNeuralNet(self.layers)
        #self.GD()
        #self.mgd(self.max_epochs,self.total_train,self.batch_size,self.learning_rate)
        #self.sgd(self.max_epochs,self.total_train,self.learning_rate)
        #self.sgd_minibatch(self.max_epochs,self.total_train,self.learning_rate,self.batch_size)
        #self.NAG(self.max_epochs,self.total_train,self.learning_rate)
        #self.NAG_minibatch(self.max_epochs,self.total_train,self.learning_rate,self.batch_size)
        self.NADAM_minibatch(self.max_epochs,self.total_train,self.learning_rate,self.batch_size)
        #self.ADAM_minibatch(self.max_epochs,self.total_train,self.learning_rate,self.batch_size)
        #self.RMSProp(self.max_epochs,self.total_train,self.learning_rate,self.batch_size)

    def forward_propagation(self,X_train_batch,layers):
        h={}
        a={}
        h["0"]=X_train_batch
        a["0"]=X_train_batch
        for l in range(0,len(layers)-2):
            W=self.W[str(l+1)]
            b=self.b[str(l+1)]
            a[str(l+1)] = (W@h[str(l)]) + b
            h[str(l+1)] = self.activation(a[str(l+1)])
        W=self.W[str(len(layers)-1)]
        b=self.b[str(len(layers)-1)]
        a[str(len(layers)-1)]=(W@h[str(len(layers)-2)])+b
        yhat=softmax(a[str(len(layers)-1)])
        h[str(len(layers)-1)]=yhat
        return h,a,yhat

    def nesterov_forward_propagation(self,X_train_batch,layers,Wold,bold):
        h={}
        a={}
        h["0"]=X_train_batch
        a["0"]=X_train_batch
        for l in range(0,len(layers)-2):
            W=Wold[str(l+1)]
            b=bold[str(l+1)]
            a[str(l+1)] = (W@h[str(l)]) + b
            h[str(l+1)] = self.activation(a[str(l+1)])
        W=Wold[str(len(layers)-1)]
        b=bold[str(len(layers)-1)]
        a[str(len(layers)-1)]=(W@h[str(len(layers)-2)])+b
        yhat=softmax(a[str(len(layers)-1)])
        h[str(len(layers)-1)]=yhat
        return h,a,yhat


    # def back_propagation(self,deriv_h,h,a,Y,layers):
    #     delw={}
    #     delb={}
    #     # deriv_h={}
    #     # deriv_a={}
    #     # deriv_w={}
    #     # deriv_b={}
    #     # print("layer number:",len(layers)-1)
    #     # print(self.W[str(len(layers)-1)].shape)
    #     # deriv_a= h[str(len(layers)-1)] - Y.T
    #     # print("shape of deriv_a: ",deriv_a.shape)
    #     # deriv_w = 1/deriv_a.shape[1] * np.dot(deriv_a,deriv_h.T)
    #     # deriv_b = 1/deriv_a.shape[1] * np.sum(deriv_a,axis=1,keepdims=True)
    #     # delw[str(len(layers)-1)]=deriv_w
    #     # delb[str(len(layers)-1)]=deriv_b
    #     # for l in range(len(layers)-2,-1,-1):
    #     #     print("layer number:",l+1)
    #     #     deriv_a= self.deriv_activation(a[str(l+1)])*deriv_h
    #     #     print("deriv_a shape:",deriv_a.shape)
    #     #     deriv_w = 1/deriv_a.shape[1] * np.dot(deriv_a,deriv_h.T)
    #     #     deriv_b = 1/deriv_a.shape[1] * np.sum(deriv_a,axis=1,keepdims=True)
    #     #     deriv_h = self.W[str(l+1)].T@deriv_a
    #     #     delw[str(l+1)]=deriv_w
    #     #     delb[str(l+1)]=deriv_b
    #     #     print(delw[str(l+1)].shape)
    #     # return delw,delb
    #     # deriv_a=a[str(len(layers)-2)]
    #     # print("shape of deriv_a: ",deriv_a.shape)
    #     # print("shape of deriv_h: ",deriv_h.shape)
    #     # for l in range(len(layers)-2,-1,-1):
    #     #     deriv_w=1/deriv_a.shape[1] * np.dot(deriv_h,deriv_a.T)
    #     #     #deriv_b=1/deriv_a.shape[1] * np.sum(deriv_a,axis=1,keepdims=True)
    #     #     deriv_b=deriv_h
    #     #     delw[str(l+1)]=deriv_w
    #     #     delb[str(l+1)]=deriv_b
    #     #     print("w shape:",deriv_w.shape)
    #     #     print("b shape:",deriv_b.shape)
    #     #     if l==0:
    #     #         deriv_a=a[str(l)]*deriv_h
    #     #         deriv_h=self.W[str(l+1)]@deriv_a
                
    #     #     else:
    #     #         deriv_a= self.deriv_activation(a[str(l)])*deriv_h                
    #     #         deriv_h= self.W[str(l+1)].T@deriv_a
    #     #         print(a[str(l)].shape)
    #     #         print(deriv_h.shape)

    #     deriv_a=a[str(len(layers)-2)]
    #     print("shape of deriv_a: ",deriv_a.shape)
    #     print("shape of deriv_h: ",deriv_h.shape)
    #     for l in range(len(layers)-2,-1,-1):
    #         if l==0:
    #             print("l==0")
    #             print(deriv_a.shape)
    #             print(deriv_h.shape)
    #         deriv_w=1/deriv_a.shape[1] * np.dot(deriv_h,deriv_a.T)
    #         deriv_b=1/deriv_a.shape[1] * np.sum(deriv_h,axis=1,keepdims=True)
    #         #deriv_b=deriv_h
    #         delw[str(l+1)]=deriv_w
    #         delb[str(l+1)]=deriv_b
    #         print("delw shape:",deriv_w.shape)
    #         print("delb shape:",deriv_b.shape)
    #         if l==0:
    #             print(self.W[str(l+1)].T.shape)
    #             deriv_a=self.W[str(l+1)].T@deriv_h
    #             deriv_h=deriv_a*h[str(l)]
    #             print(deriv_a.shape)
    #             print(deriv_h.shape)    
    #         else:
    #             print("l=",l)
    #             print(self.W[str(l+1)].shape)
    #             print(deriv_h.shape)
    #             deriv_a= self.W[str(l+1)].T@deriv_h
    #             print("done")
    #             deriv_h= deriv_a*self.deriv_activation(h[str(l)])
    #             print("h done")
    #     # print("delw length: ",len(delw))
    #     exit()
    #     return delw,delb

    # def back_propagation2(self,deriv_h,h,a,Y,layers):
    #     #deriv_a=deriv_h*a[str(len(layers)-1)]
    #     delw={}
    #     delb={}
    #     #print("shape of deriv_a:",deriv_a.shape)
    #     deriv_a=a[str(len(layers)-1)]
    #     print("shape of deriv_a:",deriv_a.shape)
    #     deriv_w=1/deriv_a.shape[1] * np.dot(deriv_a,h[str(len(layers)-2)].T)
    #     deriv_b=1/deriv_a.shape[1] * np.sum(deriv_a,axis=1,keepdims=True)
    #     delw[str(len(layers)-1)]=deriv_w
    #     delb[str(len(layers)-1)]=deriv_b
    #     for l in range(len(layers)-2,0,-1):
    #         deriv_h=self.W[str(l+1)].T@deriv_a
    #         deriv_a=deriv_h*self.deriv_activation(a[str(l)])
    #         deriv_w=1/deriv_a.shape[1] * np.dot(deriv_a,h[str(l-1)].T)
    #         deriv_b=1/deriv_a.shape[1] * np.sum(deriv_a,axis=1,keepdims=True)
    #         delw[str(l)]=deriv_w
    #         delb[str(l)]=deriv_b
    #     return delw,delb

    def back_propagation3(self,deriv_h,h,a,Y,layers):
        #deriv_a=deriv_h*a[str(len(layers)-1)]
        delw={}
        delb={}
        #print("shape of deriv_a:",deriv_a.shape)
        deriv_a=deriv_h
        #print("shape of deriv_a:",deriv_a.shape)
        deriv_w=1/deriv_a.shape[1] * np.dot(deriv_a,h[str(len(layers)-2)].T)
        deriv_b=1/deriv_a.shape[1] * np.sum(deriv_a,axis=1,keepdims=True)
        delw[str(len(layers)-1)]=deriv_w
        delb[str(len(layers)-1)]=deriv_b
        for l in range(len(layers)-2,0,-1):
            deriv_h=self.W[str(l+1)].T@deriv_a
            deriv_a=deriv_h*self.deriv_activation(a[str(l)])
            deriv_w=1/deriv_a.shape[1] * np.dot(deriv_a,h[str(l-1)].T)
            deriv_b=1/deriv_a.shape[1] * np.sum(deriv_a,axis=1,keepdims=True)
            delw[str(l)]=deriv_w
            delb[str(l)]=deriv_b
        return delw,delb




    def oneHotEncoder(self,data):
        encoded_data = np.zeros((self.num_classes,data.shape[0]))
        for i in range(data.shape[0]):
            class_label=data[i]
            encoded_data[int(class_label)][i]=1
        return encoded_data

    def initializeNeuralNet(self,layers):
        W={}
        b={}
        for l in range(0, len(layers) - 1):
            W[str(l + 1)] = self.initializer(size=[layers[l + 1], layers[l]])
            b[str(l + 1)] = np.ones((layers[l + 1], 1))
            print("Layer "+str(l+1)+" W shape:"+str(W[str(l+1)].shape))
            print("Layer "+str(l+1)+" b shape:"+str(b[str(l+1)].shape))
        return W,b

    def GD(self):
        for epoch in range(0,self.max_epochs):
            print("Epoch: ",epoch)
            h,a,y_hat=self.forward_propagation(self.X_train_ip,self.layers)
            print("h: ",h["3"].shape)
            print("a: ",a["3"].shape)
            print("y: ",y_hat.shape)
            print("Loss: ",crossEntrophyLoss(self.Y_train_ip,y_hat))
            print("Accuracy: ",accuracy(self.Y_train_ip,y_hat,self.total_train))
            deriv_h=deriv_crossEntrophyLoss(self.Y_train_ip,y_hat)
            delw,delb=self.back_propagation2(deriv_h,h,a,self.Y_train_ip.reshape(self.Y_train_ip.shape[1],self.num_classes),self.layers)
            layers=self.layers
            print(len(delw))
            print(len(self.W))
            for l in range(0,len(self.W)):
                print("l",l+1)
                print(delw[str(l+1)].shape)
                print(self.W[str(l+1)].shape)
                #print("delw shape:",delw[str(l+1)].shape)
                #print("w shape: ",self.W[str(l+1)].shape)
                self.W[str(l+1)]=self.W[str(l+1)]-self.learning_rate*delw[str(l+1)]
                self.b[str(l+1)]=self.b[str(l+1)]-self.learning_rate*delb[str(l+1)]

    def sgd(self,epochs,total_train,learning_rate):
        
        training_acc=[]
        val_loss=[]
        for epoch in range(0,self.max_epochs):
            training_loss=[]
            for i in range(self.total_train):
                h,a,y_hat=self.forward_propagation(self.X_train_ip[:,i].reshape(self.flatten_ip_feat_size,1),self.layers)
                # print("h: ",h["3"].shape)
                # print("a: ",a["3"].shape)
                #print("y: ",y_hat.shape)
                # print("Loss: ",crossEntrophyLoss(self.Y_train_ip,y_hat))
                training_loss.append(crossEntrophyLoss(self.Y_train_ip[:,i].reshape(self.num_classes,1),y_hat))
                # print("Accuracy: ",accuracy(self.Y_train_ip,y_hat,self.total_train))
                deriv_h=deriv_crossEntrophyLoss(self.Y_train_ip[:,i].reshape(self.num_classes,1),y_hat)
                delw,delb=self.back_propagation3(deriv_h,h,a,self.Y_train_ip[:,i].reshape(self.num_classes,1),self.layers)
                layers=self.layers
                # print(len(delw))
                # print(len(self.W))
                for l in range(0,len(self.W)):
                    # print("l",l+1)
                    # print(delw[str(l+1)].shape)
                    # print(self.W[str(l+1)].shape)
                    #print("delw shape:",delw[str(l+1)].shape)
                    #print("w shape: ",self.W[str(l+1)].shape)
                    self.W[str(l+1)]=self.W[str(l+1)]-self.learning_rate*delw[str(l+1)]
                    self.b[str(l+1)]=self.b[str(l+1)]-self.learning_rate*delb[str(l+1)]
            Y_pred = self.predict(self.X_train_ip)
            
            print("Epoch: "+str(epoch)+" Training loss: "+str(np.mean(training_loss))+" Training accuracy: "+str(accuracy(self.Y_train_ip, Y_pred, self.total_train))+" Validation accuracy: "+str(accuracy(self.Y_val_ip, self.predict(self.X_val_ip), self.X_val_ip.shape[0])))

    def sgd_minibatch(self,epochs,total_train,learning_rate,batch_size):
        val_loss=[]
        
        for epoch in range(0,self.max_epochs):
            points_seen=0
            training_loss=[]
            for i in range(self.total_train):
                h,a,y_hat=self.forward_propagation(self.X_train_ip[:,i].reshape(self.flatten_ip_feat_size,1),self.layers)
                # print("h: ",h["3"].shape)
                # print("a: ",a["3"].shape)
                #print("y: ",y_hat.shape)
                # print("Loss: ",crossEntrophyLoss(self.Y_train_ip,y_hat))
                training_loss.append(crossEntrophyLoss(self.Y_train_ip[:,i].reshape(self.num_classes,1),y_hat))
                # print("Accuracy: ",accuracy(self.Y_train_ip,y_hat,self.total_train))
                deriv_h=deriv_crossEntrophyLoss(self.Y_train_ip[:,i].reshape(self.num_classes,1),y_hat)
                delw,delb=self.back_propagation3(deriv_h,h,a,self.Y_train_ip[:,i].reshape(self.num_classes,1),self.layers)
                layers=self.layers
                # print(len(delw))
                # print(len(self.W))
                points_seen=points_seen+1
                if points_seen%batch_size==0:
                    for l in range(0,len(self.W)):
                        # print("l",l+1)
                        # print(delw[str(l+1)].shape)
                        # print(self.W[str(l+1)].shape)
                        #print("delw shape:",delw[str(l+1)].shape)
                        #print("w shape: ",self.W[str(l+1)].shape)
                        self.W[str(l+1)]=self.W[str(l+1)]-self.learning_rate*delw[str(l+1)]
                        self.b[str(l+1)]=self.b[str(l+1)]-self.learning_rate*delb[str(l+1)]
            Y_pred = self.predict(self.X_train_ip)
            
            print("Epoch: "+str(epoch)+" Training loss: "+str(np.mean(training_loss))+" Training accuracy: "+str(accuracy(self.Y_train_ip, Y_pred, self.total_train))+" Validation accuracy: "+str(accuracy(self.Y_val_ip, self.predict(self.X_val_ip), self.X_val_ip.shape[0])))


    def NAG_minibatch(self,epochs,total_train,learning_rate,batch_size):
        training_loss=[]
        beta=0.9
        prev_vw=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(0,len(self.layers)-1)]
        prev_vb=[np.zeros((self.layers[l+1],1)) for l in range(0,len(self.layers)-1)]
        for epoch in range(0,self.max_epochs):
            points_seen=0
            training_loss=[]
            v_w=[beta*prev_vw[i] for i in range(0,len(self.layers)-1)]
            v_b=[beta*prev_vb[i] for i in range(0,len(self.layers)-1)]
            for i in range(self.total_train):
                W={}
                b={}
                for l in range(0,len(self.W)):
                    W[str(l+1)]=self.W[str(l+1)]-v_w[l]
                    b[str(l+1)]=self.b[str(l+1)]-v_b[l]
                h,a,y_hat=self.nesterov_forward_propagation(self.X_train_ip[:,i].reshape(self.flatten_ip_feat_size,1),self.layers,W,b)
                training_loss.append(crossEntrophyLoss(self.Y_train_ip[:,i].reshape(self.num_classes,1),y_hat))
                deriv_h=deriv_crossEntrophyLoss(self.Y_train_ip[:,i].reshape(self.num_classes,1),y_hat)
                delw,delb=self.back_propagation3(deriv_h,h,a,self.Y_train_ip[:,i].reshape(self.num_classes,1),self.layers)
                layers=self.layers
                points_seen=points_seen+1
                if points_seen%batch_size == 0:
                    for l in range(0,len(self.W)):
                        v_w[l]=beta*prev_vw[l]+learning_rate*delw[str(l+1)]
                        v_b[l]=beta*prev_vb[l]+learning_rate*delb[str(l+1)]
                    for l in range(0,len(self.W)):
                        self.W[str(l+1)]=self.W[str(l+1)]-v_w[l]
                        self.b[str(l+1)]=self.b[str(l+1)]-v_b[l]
                    prev_vw=v_w
                    prev_vb=v_b
            Y_pred = self.predict(self.X_train_ip)
            print("Epoch: "+str(epoch)+" Training loss: "+str(np.mean(training_loss))+" Training accuracy: "+str(accuracy(self.Y_train_ip, Y_pred, self.total_train))+" Validation accuracy: "+str(accuracy(self.Y_val_ip, self.predict(self.X_val_ip), self.X_val_ip.shape[0])))


    def NADAM_minibatch(self,epochs,total_train,learning_rate,batch_size):
        
        beta1=0.5
        beta2=0.5
        eps=0.000001
        m_w=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(len(self.layers)-1)]
        m_b=[np.zeros((self.layers[l+1],1)) for l in range(len(self.layers)-1)]

        v_w=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(len(self.layers)-1)]
        v_b=[np.zeros((self.layers[l+1],1)) for l in range(len(self.layers)-1)]

        m_w_hat=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(len(self.layers)-1)]
        m_b_hat=[np.zeros((self.layers[l+1],1)) for l in range(len(self.layers)-1)]

        v_w_hat=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(len(self.layers)-1)]
        v_b_hat=[np.zeros((self.layers[l+1],1)) for l in range(len(self.layers)-1)]

        
        for epoch in range(0,self.max_epochs):
            points_seen=0
            training_loss=[]
            for i in range(self.total_train):
                h,a,y_hat=self.forward_propagation(self.X_train_ip[:,i].reshape(self.flatten_ip_feat_size,1),self.layers)
                training_loss.append(crossEntrophyLoss(self.Y_train_ip[:,i].reshape(self.num_classes,1),y_hat))
                deriv_h=deriv_crossEntrophyLoss(self.Y_train_ip[:,i].reshape(self.num_classes,1),y_hat)
                delw,delb=self.back_propagation3(deriv_h,h,a,self.Y_train_ip[:,i].reshape(self.num_classes,1),self.layers)
                points_seen=points_seen+1
                if points_seen%batch_size==0:
                    for l in range(len(self.layers)-1):
                        m_w[l]=beta1*m_w[l]+(1-beta1)*delw[str(l+1)]
                        m_b[l]=beta1*m_b[l]+(1-beta1)*delb[str(l+1)]
                        v_w[l]=beta2*v_w[l]+(1-beta2)*delw[str(l+1)]**2
                        v_b[l]=beta2*v_b[l]+(1-beta2)*delb[str(l+1)]**2
                        m_w_hat[l]=m_w[l]/(1-beta1**(epoch+1))
                        m_b_hat[l]=m_b[l]/(1-beta1**(epoch+1))
                        v_w_hat[l]=v_w[l]/(1-beta2**(epoch+1))
                        v_b_hat[l]=v_b[l]/(1-beta2**(epoch+1))
                    for l in range(0,len(self.W)):
                        self.W[str(l+1)]=self.W[str(l+1)]-(learning_rate/np.sqrt(v_w_hat[l]+eps))*(beta1*m_w_hat[l]+(1-beta1)*delw[str(l+1)]/(1-beta1**(epoch+1)))
                        self.b[str(l+1)]=self.b[str(l+1)]-(learning_rate/np.sqrt(v_b_hat[l]+eps))*(beta1*m_b_hat[l]+(1-beta1)*delb[str(l+1)]/(1-beta1**(epoch+1)))
            Y_pred = self.predict(self.X_train_ip)
            print("Epoch: "+str(epoch)+" Training loss: "+str(np.mean(training_loss))+" Training accuracy: "+str(accuracy(self.Y_train_ip, Y_pred, self.total_train))+" Validation accuracy: "+str(accuracy(self.Y_val_ip, self.predict(self.X_val_ip), self.X_val_ip.shape[0])))


    def ADAM_minibatch(self,epochs,total_train,learning_rate,batch_size):
        beta1=0.9
        beta2=0.99
        eps=1e-10
        m_w=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(len(self.layers)-1)]
        m_b=[np.zeros((self.layers[l+1],1)) for l in range(len(self.layers)-1)]

        v_w=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(len(self.layers)-1)]
        v_b=[np.zeros((self.layers[l+1],1)) for l in range(len(self.layers)-1)]

        m_w_hat=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(len(self.layers)-1)]
        m_b_hat=[np.zeros((self.layers[l+1],1)) for l in range(len(self.layers)-1)]

        v_w_hat=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(len(self.layers)-1)]
        v_b_hat=[np.zeros((self.layers[l+1],1)) for l in range(len(self.layers)-1)]

        for epoch in range(0,self.max_epochs):
            points_seen=0
            training_loss=[]
            for i in range(self.total_train):
                h,a,y_hat=self.forward_propagation(self.X_train_ip[:,i].reshape(self.flatten_ip_feat_size,1),self.layers)
                training_loss.append(crossEntrophyLoss(self.Y_train_ip[:,i].reshape(self.num_classes,1),y_hat))
                deriv_h=deriv_crossEntrophyLoss(self.Y_train_ip[:,i].reshape(self.num_classes,1),y_hat)
                delw,delb=self.back_propagation3(deriv_h,h,a,self.Y_train_ip[:,i].reshape(self.num_classes,1),self.layers)
                points_seen=points_seen+1
                if points_seen%batch_size==0:
                    for l in range(len(self.layers)-1):
                        m_w[l]=beta1*m_w[l]+(1-beta1)*delw[str(l+1)]
                        m_b[l]=beta1*m_b[l]+(1-beta1)*delb[str(l+1)]
                        v_w[l]=beta2*v_w[l]+(1-beta2)*delw[str(l+1)]**2
                        v_b[l]=beta2*v_b[l]+(1-beta2)*delb[str(l+1)]**2
                        m_w_hat[l]=m_w[l]/(1-beta1**(epoch+1))
                        m_b_hat[l]=m_b[l]/(1-beta1**(epoch+1))
                        v_w_hat[l]=v_w[l]/(1-beta2**(epoch+1))
                        v_b_hat[l]=v_b[l]/(1-beta2**(epoch+1))
                    for l in range(0,len(self.W)):
                        self.W[str(l+1)]=self.W[str(l+1)]-((learning_rate)/(np.sqrt(v_w_hat[l]+eps)))*m_w_hat[l]
                        self.b[str(l+1)]=self.b[str(l+1)]-((learning_rate)/(np.sqrt(v_b_hat[l]+eps)))*m_b_hat[l]
            Y_pred = self.predict(self.X_train_ip)
            print("Epoch: "+str(epoch)+" Training loss: "+str(np.mean(training_loss))+" Training accuracy: "+str(accuracy(self.Y_train_ip, Y_pred, self.total_train))+" Validation accuracy: "+str(accuracy(self.Y_val_ip, self.predict(self.X_val_ip), self.X_val_ip.shape[0])))

    def mgd_minibatch(self,epochs,total_train,batch_size,learning_rate):
        beta=0.9
        prev_vw=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(0,len(self.layers)-1)]
        prev_vb=[np.zeros((self.layers[l+1],1)) for l in range(0,len(self.layers)-1)]
        for epoch in range(0,self.max_epochs):
            points_seen=0
            training_loss=[]
            for i in range(self.total_train):
                W={}
                b={}
                h,a,y_hat=self.nesterov_forward_propagation(self.X_train_ip[:,i].reshape(self.flatten_ip_feat_size,1),self.layers,W,b)
                training_loss.append(crossEntrophyLoss(self.Y_train_ip[:,i].reshape(self.num_classes,1),y_hat))
                deriv_h=deriv_crossEntrophyLoss(self.Y_train_ip[:,i].reshape(self.num_classes,1),y_hat)
                delw,delb=self.back_propagation3(deriv_h,h,a,self.Y_train_ip[:,i].reshape(self.num_classes,1),self.layers)
                layers=self.layers
                points_seen=points_seen+1
                if points_seen%batch_size == 0:
                    for l in range(0,len(self.W)):
                        v_w[l]=beta*prev_vw[l]+learning_rate*delw[str(l+1)]
                        v_b[l]=beta*prev_vb[l]+learning_rate*delb[str(l+1)]
                    for l in range(0,len(self.W)):
                        self.W[str(l+1)]=self.W[str(l+1)]-v_w[l]
                        self.b[str(l+1)]=self.b[str(l+1)]-v_b[l]
                    prev_vw=v_w
                    prev_vb=v_b
            Y_pred = self.predict(self.X_train_ip)
            print("Epoch: "+str(epoch)+" Training loss: "+str(np.mean(training_loss))+" Training accuracy: "+str(accuracy(self.Y_train_ip, Y_pred, self.total_train))+" Validation accuracy: "+str(accuracy(self.Y_val_ip, self.predict(self.X_val_ip), self.X_val_ip.shape[0])))

    def RMSProp(self,epochs,total_train,learning_rate,batch_size):
        beta=0.9
        eps=1e-4
        v_w=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(len(self.layers)-1)]
        v_b=[np.zeros((self.layers[l+1],1)) for l in range(len(self.layers)-1)]
        for epoch in range(0,self.max_epochs):
            points_seen=0
            training_loss=[]
            for i in range(0,self.total_train):
                h,a,y_hat=self.forward_propagation(self.X_train_ip[:,i].reshape(self.flatten_ip_feat_size,1),self.layers)
                training_loss.append(crossEntrophyLoss(self.Y_train_ip[:,i].reshape(self.num_classes,1),y_hat))
                deriv_h=deriv_crossEntrophyLoss(self.Y_train_ip[:,i].reshape(self.num_classes,1),y_hat)
                delw,delb=self.back_propagation3(deriv_h,h,a,self.Y_train_ip[:,i].reshape(self.num_classes,1),self.layers)
                points_seen=points_seen+1
                if points_seen%batch_size==0:
                    for l in range(0,len(self.layers)-1):
                        v_w[l]=beta*v_w[l]+(1-beta)*delw[str(l+1)]**2
                        v_b[l]=beta*v_b[l]+(1-beta)*delb[str(l+1)]**2
                    for l in range(0,len(self.W)):
                        self.W[str(l+1)]=self.W[str(l+1)]-((learning_rate)/(np.sqrt(v_w[l]+eps)))*delw[str(l+1)]
                        self.b[str(l+1)]=self.b[str(l+1)]-((learning_rate)/(np.sqrt(v_b[l]+eps)))*delb[str(l+1)]
            Y_pred = self.predict(self.X_train_ip)
            print("Epoch: "+str(epoch)+" Training loss: "+str(np.mean(training_loss))+" Training accuracy: "+str(accuracy(self.Y_train_ip, Y_pred, self.total_train))+" Validation accuracy: "+str(accuracy(self.Y_val_ip, self.predict(self.X_val_ip), self.X_val_ip.shape[0])))
   
    
    def predict(self,X):
            Y_pred = [] 
            H,A,Y_hat=self.forward_propagation(X,self.layers)
            return Y_hat