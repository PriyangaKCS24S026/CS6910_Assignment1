import numpy as np
import scipy as sp
import wandb
import time

#np.random.seed(103)

##Activation functions
def relu(x):
    x[x<=0]=0
    return x

def leaky_relu(x):
    return np.where(x>0,x,x*0.01)

def deriv_leaky_relu(x):
    x_der=np.ones(x.shape)
    x_der[x_der<=0]=0.01*x_der[x_der<=0]
    return x_der

def deriv_relu(x):
    x_der=np.ones(x.shape)
    x_der[x_der<=0]=0
    return x_der

def sigmoid(x):
    return 1/(1+np.exp(-x))

def deriv_sigmoid(x):
    return sigmoid(x)*(1-sigmoid(x))

def tanh(x):
    return (np.exp(x) - np.exp(-x))/(np.exp(x)+np.exp(-x))

def deriv_tanh(x):
    return 1 - tanh(x)**2
###

def softmax(x):
    #print(np.exp(x))
    #print(np.sum(np.exp(x)))
    #return np.exp(x) / np.sum(np.exp(x))
    norm_x=x-np.max(x)
    return np.exp(norm_x)/np.sum(np.exp(norm_x))

##intialization
def Xavier_initializer(size):
    std=np.sqrt(2 /(size[0] + size[1]))
    return np.random.normal(0,std,size=(size[0],size[1]))

def random_initializer(size):
    return np.random.normal(0,1,size=(size[0],size[1]))

def he_initializer(size):
    std=np.sqrt(2/size[0])
    return np.random.normal(0,std,size=(size[0],size[1]))

##Loss Functions
def crossEntrophyLoss(y,y_hat):
    eps=1e-8
    cross_entrophy=[-y[i]*np.log(y_hat[i]+eps) for i in range(len(y))]
    cross_entrophy=np.sum(cross_entrophy)
    return cross_entrophy

def deriv_crossEntrophyLoss(y,y_hat):
    return -(y-y_hat),-(y-y_hat)

def mean_squared_errorLoss(y,y_hat):
    return np.mean((y-y_hat)**2)

def deriv_mean_squared_errorLoss(y,y_hat):
    return 2*np.mean(y-y_hat),(y_hat-y)*y_hat -y_hat*((y_hat-y).T@y_hat)

##Accuracy
def calc_Accuracy(Y,Y_hat,total_train):
    count=0
    for i in range(total_train):
        y_label=np.argmax(Y[:,i])
        y_hat_label=np.argmax(Y_hat[:,i])
        if y_label==y_hat_label:
            count=count+1
    accuracy=count/total_train
    return accuracy

class NeuralNetwork:

    def __init__ (self,X_train,Y_train,X_val,Y_val,max_epochs,num_hidden_layers,num_hidden_neurons,weight_decay,learning_rate,optimizer,batch_size,initialization,activation,loss,X_test,Y_test):
        
        self.total_classes = len(np.unique(Y_train))
        self.num_hidden_layers = num_hidden_layers
        self.num_hidden_neurons = num_hidden_neurons
        self.flatten_ip_feat_size = X_train.shape[1]*X_train.shape[2]
        self.total_train = X_train.shape[0]
        print("Num classes: ",self.total_classes)
        print("Num hidden layers: ",self.num_hidden_layers)
        print("Num hidden neurons: ",self.num_hidden_neurons)
        print("Total number of train samples: ",self.total_train)
        print("Number of features: ",self.flatten_ip_feat_size)

        #Layers size
        self.layers = []
        self.layers.append(self.flatten_ip_feat_size)
        self.layers.extend(num_hidden_layers*[num_hidden_neurons])
        self.layers.append(self.total_classes)

        print("Layers: ",self.layers)

        ##Preparing input and output
        self.X_train_ip=X_train.reshape(X_train.shape[0], X_train.shape[1] * X_train.shape[2]).T
        self.X_train_ip=self.X_train_ip/255

        self.X_val_ip=X_val.reshape(X_val.shape[0],X_val.shape[1]*X_val.shape[2]).T
        self.X_val_ip=self.X_val_ip/255

        self.X_test_ip=X_test.reshape(X_test.shape[0],X_test.shape[1]*X_test.shape[2]).T
        self.X_test_ip=self.X_test_ip/255

        print("Shape of X_train: ",self.X_train_ip.shape)

        self.Y_train_ip = self.oneHotEncoder(Y_train)
        self.Y_val_ip = self.oneHotEncoder(Y_val)
        self.Y_test_ip = self.oneHotEncoder(Y_test)

        print("Shape of Y_train: ",self.Y_train_ip.shape)

        self.max_epochs = max_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        
        self.activations_map = {"sigmoid": sigmoid, "tanh": tanh, "ReLU": relu,"LRelu":leaky_relu}
        self.deriv_activations_map = {"sigmoid": deriv_sigmoid,"tanh": deriv_tanh,"ReLU": deriv_relu,"LRelu":deriv_leaky_relu}
        self.Initializer_map = {"random": random_initializer,"Xavier": Xavier_initializer,"he":he_initializer}
        self.optimizers_map = {"momentum":self.mgd_minibatch,"nag":self.nag_minibatch,"adam":self.adam_minibatch,"sgd":self.sgd_minibatch,"rmsprop":self.rmsprop,"nadam":self.nadam_minibatch}
        self.loss_map = {"cross_entropy":crossEntrophyLoss,"mean_squared_error":mean_squared_errorLoss}
        self.deriv_loss_map={"cross_entropy":deriv_crossEntrophyLoss,"mean_squared_error":deriv_mean_squared_errorLoss}

        self.activation = self.activations_map[activation]
        self.deriv_activation = self.deriv_activations_map[activation]
        if activation=="ReLU":
            self.activation=self.activations_map["LRelu"]
            self.deriv_activation=self.deriv_activations_map["LRelu"]
        if activation=="ReLU" and initialization=="Xavier":
            self.initializer = self.Initializer_map["he"]
        else:
            self.initializer = self.Initializer_map[initialization]
        #self.initializer=self.Initializer_map[initialization]
        self.loss_func = self.loss_map[loss]
        self.deriv_loss_func=self.deriv_loss_map[loss]
        self.optimizer = self.optimizers_map[optimizer]
        self.weight_decay=weight_decay
        self.W,self.b=self.initializeNeuralNet(self.layers)
        self.i=0
        #self.GD()
        #self.mgd(self.max_epochs,self.total_train,self.batch_size,self.learning_rate)
        #self.sgd(self.max_epochs,self.total_train,self.learning_rate)
        #self.sgd_minibatch(self.max_epochs,self.total_train,self.learning_rate,self.batch_size)
        #self.nag(self.max_epochs,self.total_train,self.learning_rate)
        #self.nag_minibatch(self.max_epochs,self.total_train,self.learning_rate,self.batch_size)
        #self.nadam_minibatch(self.max_epochs,self.total_train,self.learning_rate,self.batch_size)
        #self.adam_minibatch(self.max_epochs,self.total_train,self.learning_rate,self.batch_size)
        #self.rmsprop(self.max_epochs,self.total_train,self.learning_rate,self.batch_size)

    def L2Regularisation(self,weight_decay):
        #return weight_decay*np.sum(np.linalg.norm(self.W[l+1])**2 for l in range(len(self.W)))
        return weight_decay*np.sum([np.dot(self.W[l+1].T,self.W[l+1]) for l in range(len(self.W))])

    
    def forward_propagation(self,X_train,layers):
        h={}
        a={}
        h[0]=X_train
        a[0]=X_train
        for l in range(0,len(layers)-2):
            W=self.W[l+1]
            b=self.b[l+1]
            a[l+1]=(W@h[l])+b
            h[l+1]=self.activation(a[l+1])
        W=self.W[len(layers)-1]
        b=self.b[len(layers)-1]
        a[len(layers)-1]=(W@h[len(layers)-2])+b
        yhat=softmax(a[len(layers)-1])
        h[len(layers)-1]=yhat
        return h,a,yhat

    def nesterov_forward_propagation(self,X_train,layers,Wold,bold):
        h={}
        a={}
        h[0]=X_train
        a[0]=X_train
        for l in range(0,len(layers)-2):
            W=Wold[l+1]
            b=bold[l+1]
            a[l+1]=(W@h[l]) + b
            h[l+1]=self.activation(a[l+1])
        W=Wold[len(layers)-1]
        b=bold[len(layers)-1]
        a[len(layers)-1]=(W@h[len(layers)-2])+b
        yhat=softmax(a[len(layers)-1])
        h[len(layers)-1]=yhat
        return h,a,yhat

    def back_propagation3(self,deriv_a,deriv_h,h,a,Y,layers):
        delw={}
        delb={}
        #deriv_a=deriv_h
        deriv_w=np.dot(deriv_a,h[len(layers)-2].T)
        deriv_b=np.sum(deriv_a,axis=1,keepdims=True)
        delw[len(layers)-1]=deriv_w
        delb[len(layers)-1]=deriv_b
        for l in range(len(layers)-2,0,-1):
            deriv_h=self.W[l+1].T@deriv_a
            deriv_a=deriv_h*self.deriv_activation(a[l])
            deriv_w=np.dot(deriv_a,h[l-1].T)
            deriv_b=np.sum(deriv_a,axis=1,keepdims=True)
            if np.linalg.norm(deriv_w)>=1.0:
                deriv_w=(1.0*deriv_w)/(np.linalg.norm(deriv_w))
            delw[l]=deriv_w
            delb[l]=deriv_b
        return delw,delb


    def oneHotEncoder(self,data):
        encoded_data = np.zeros((self.total_classes,data.shape[0]))
        for i in range(data.shape[0]):
            class_label=data[i]
            encoded_data[int(class_label)][i]=1
        return encoded_data

    def initializeNeuralNet(self,layers):
        W={}
        b={}
        for l in range(0,len(layers)-1):
            W[l+1]=self.initializer(size=[layers[l + 1],layers[l]])
            b[l+1]=np.ones((layers[l + 1],1))
            print("Layer "+str(l+1)+" W shape:"+str(W[l+1].shape))
            print("Layer "+str(l+1)+" b shape:"+str(b[l+1].shape))
        return W,b
    
    def sgd_minibatch(self,epochs,total_train,learning_rate,batch_size):
        train_loss=[]
        train_acc=[]
        val_acc=[]
        for epoch in range(0,self.max_epochs):
            points_seen=0
            training_loss=[]
            delw={}
            delb={}
            for l in range(0,len(self.layers)-1):
                delw[l+1]=np.zeros((self.layers[l+1], self.layers[l]))
                delb[l+1]=np.zeros((self.layers[l+1],1))
            for i in range(self.total_train):
                h,a,y_hat=self.forward_propagation(self.X_train_ip[:,i].reshape(self.flatten_ip_feat_size,1),self.layers)
                # print("h: ",h["3"].shape)
                # print("a: ",a["3"].shape)
                #print("y: ",y_hat.shape)
                # print("Loss: ",crossEntrophyLoss(self.Y_train_ip,y_hat))
                training_loss.append(self.loss_func(self.Y_train_ip[:,i].reshape(self.total_classes,1),y_hat))
                # print("Accuracy: ",accuracy(self.Y_train_ip,y_hat,self.total_train))
                deriv_h,deriv_a=self.deriv_loss_func(self.Y_train_ip[:,i].reshape(self.total_classes,1),y_hat)
                grad_w,grad_b=self.back_propagation3(deriv_a,deriv_h,h,a,self.Y_train_ip[:,i].reshape(self.total_classes,1),self.layers)
                for l in range(0,len(self.layers)-1):
                    delw[l+1]=grad_w[l+1]+delw[l+1]
                    delb[l+1]=grad_b[l+1]+delb[l+1]
                layers=self.layers
                # print(len(delw))
                # print(len(self.W))
                points_seen=points_seen+1
                if points_seen%batch_size==0:
                    for l in range(0,len(self.W)):
                        # print("l",l+1)
                        # print(delw[l+1].shape)
                        # print(self.W[l+1].shape)
                        #print("delw shape:",delw[l+1].shape)
                        #print("w shape: ",self.W[l+1].shape)
                        self.W[l+1]=self.W[l+1]-self.learning_rate*delw[l+1]-(self.learning_rate*self.weight_decay*self.W[l+1])
                        self.b[l+1]=self.b[l+1]-self.learning_rate*delb[l+1]
                    for l in range(0,len(self.layers)-1):
                        delw[l+1]=np.zeros((self.layers[l+1], self.layers[l]))
                        delb[l+1]=np.zeros((self.layers[l+1],1))
            Y_pred = self.predict(self.X_train_ip)
            mean_loss=np.mean(training_loss)
            train_loss.append(mean_loss)
            accuracy=calc_Accuracy(self.Y_train_ip, Y_pred, self.total_train)
            train_acc.append(accuracy)
            val_accuracy=calc_Accuracy(self.Y_val_ip, self.predict(self.X_val_ip), self.X_val_ip.shape[0])
            val_acc.append(val_accuracy)
            wandb.log({'epoch':epoch,'loss':mean_loss,'training_accuracy':accuracy,'validation_accuracy':val_accuracy})
            #print("Epoch: "+str(epoch)+" Training loss: "+str(np.mean(training_loss))+" Training accuracy: "+str(accuracy(self.Y_train_ip, Y_pred, self.total_train))+" Validation accuracy: "+str(accuracy(self.Y_val_ip, self.predict(self.X_val_ip), self.X_val_ip.shape[0])))


    def nag_minibatch(self,epochs,total_train,learning_rate,batch_size):
        train_loss=[]
        train_acc=[]
        val_acc=[]
        beta=0.9
        prev_vw=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(0,len(self.layers)-1)]
        prev_vb=[np.zeros((self.layers[l+1],1)) for l in range(0,len(self.layers)-1)]
        for epoch in range(0,self.max_epochs):
            delw={}
            delb={}
            for l in range(0,len(self.layers)-1):
                delw[l+1]=np.zeros((self.layers[l+1], self.layers[l]))
                delb[l+1]=np.zeros((self.layers[l+1],1))
            points_seen=0
            training_loss=[]
            v_w=[beta*prev_vw[i] for i in range(0,len(self.layers)-1)]
            v_b=[beta*prev_vb[i] for i in range(0,len(self.layers)-1)]
            for i in range(self.total_train):
                W={}
                b={}
                for l in range(0,len(self.W)):
                    W[l+1]=self.W[l+1]-v_w[l]
                    b[l+1]=self.b[l+1]-v_b[l]
                h,a,y_hat=self.nesterov_forward_propagation(self.X_train_ip[:,i].reshape(self.flatten_ip_feat_size,1),self.layers,W,b)
                training_loss.append(self.loss_func(self.Y_train_ip[:,i].reshape(self.total_classes,1),y_hat))
                deriv_h,deriv_a=self.deriv_loss_func(self.Y_train_ip[:,i].reshape(self.total_classes,1),y_hat)
                grad_w,grad_b=self.back_propagation3(deriv_a,deriv_h,h,a,self.Y_train_ip[:,i].reshape(self.total_classes,1),self.layers)
                for l in range(0,len(self.layers)-1):
                    delw[l+1]=grad_w[l+1]+delw[l+1]
                    delb[l+1]=grad_b[l+1]+delb[l+1]
                layers=self.layers
                points_seen=points_seen+1
                if points_seen%batch_size == 0:
                    for l in range(0,len(self.W)):
                        v_w[l]=beta*prev_vw[l]+learning_rate*delw[l+1]
                        v_b[l]=beta*prev_vb[l]+learning_rate*delb[l+1]
                    for l in range(0,len(self.W)):
                        self.W[l+1]=self.W[l+1]-v_w[l] -(self.learning_rate*self.weight_decay*self.W[l+1])
                        self.b[l+1]=self.b[l+1]-v_b[l]
                    for l in range(0,len(self.layers)-1):
                        delw[l+1]=np.zeros((self.layers[l+1], self.layers[l]))
                        delb[l+1]=np.zeros((self.layers[l+1],1))
                    prev_vw=v_w
                    prev_vb=v_b
            Y_pred = self.predict(self.X_train_ip)
            mean_loss=np.mean(training_loss)
            train_loss.append(mean_loss)
            accuracy=calc_Accuracy(self.Y_train_ip, Y_pred, self.total_train)
            train_acc.append(accuracy)
            val_accuracy=calc_Accuracy(self.Y_val_ip, self.predict(self.X_val_ip), self.X_val_ip.shape[0])
            val_acc.append(val_accuracy)
            wandb.log({'epoch':epoch,'loss':mean_loss,'training_accuracy':accuracy,'validation_accuracy':val_accuracy})
            #print("Epoch: "+str(epoch)+" Training loss: "+str(np.mean(training_loss))+" Training accuracy: "+str(accuracy(self.Y_train_ip, Y_pred, self.total_train))+" Validation accuracy: "+str(accuracy(self.Y_val_ip, self.predict(self.X_val_ip), self.X_val_ip.shape[0])))


    def nadam_minibatch(self,epochs,total_train,learning_rate,batch_size):
        train_loss=[]
        train_acc=[]
        val_acc=[]
        beta1=0.9
        beta2=0.99
        eps=1e-8
        m_w=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(len(self.layers)-1)]
        m_b=[np.zeros((self.layers[l+1],1)) for l in range(len(self.layers)-1)]
        v_w=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(len(self.layers)-1)]
        v_b=[np.zeros((self.layers[l+1],1)) for l in range(len(self.layers)-1)]
        m_w_hat=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(len(self.layers)-1)]
        m_b_hat=[np.zeros((self.layers[l+1],1)) for l in range(len(self.layers)-1)]
        v_w_hat=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(len(self.layers)-1)]
        v_b_hat=[np.zeros((self.layers[l+1],1)) for l in range(len(self.layers)-1)]

        for epoch in range(0,self.max_epochs):
            delw={}
            delb={}
            for l in range(0,len(self.layers)-1):
                delw[l+1]=np.zeros((self.layers[l+1], self.layers[l]))
                delb[l+1]=np.zeros((self.layers[l+1],1))
            points_seen=0
            training_loss=[]
            for i in range(total_train):
                h,a,y_hat=self.forward_propagation(self.X_train_ip[:,i].reshape(self.flatten_ip_feat_size,1),self.layers)
                training_loss.append(self.loss_func(self.Y_train_ip[:,i].reshape(self.total_classes,1),y_hat))
                deriv_h,deriv_a=self.deriv_loss_func(self.Y_train_ip[:,i].reshape(self.total_classes,1),y_hat)
                grad_w,grad_b=self.back_propagation3(deriv_a,deriv_h,h,a,self.Y_train_ip[:,i].reshape(self.total_classes,1),self.layers)
                for l in range(0,len(self.layers)-1):
                    delw[l+1]=grad_w[l+1]+delw[l+1]
                    delb[l+1]=grad_b[l+1]+delb[l+1]
                points_seen=points_seen+1
                if points_seen%batch_size==0:
                    for l in range(len(self.layers)-1):
                        m_w[l]=beta1*m_w[l]+(1-beta1)*delw[l+1]
                        m_b[l]=beta1*m_b[l]+(1-beta1)*delb[l+1]
                        v_w[l]=beta2*v_w[l]+(1-beta2)*delw[l+1]**2
                        v_b[l]=beta2*v_b[l]+(1-beta2)*delb[l+1]**2
                        m_w_hat[l]=m_w[l]/(1-beta1**(epoch+1))
                        m_b_hat[l]=m_b[l]/(1-beta1**(epoch+1))
                        v_w_hat[l]=v_w[l]/(1-beta2**(epoch+1))
                        v_b_hat[l]=v_b[l]/(1-beta2**(epoch+1))
                    for l in range(0,len(self.W)):
                        self.W[l+1]=self.W[l+1]-(learning_rate/np.sqrt(v_w_hat[l]+eps))*(beta1*m_w_hat[l]+(1-beta1)*delw[l+1]/(1-beta1**(epoch+1))) - (learning_rate*self.weight_decay*self.W[l+1])
                        self.b[l+1]=self.b[l+1]-(learning_rate/np.sqrt(v_b_hat[l]+eps))*(beta1*m_b_hat[l]+(1-beta1)*delb[l+1]/(1-beta1**(epoch+1)))
                        #self.W[l+1]=self.W[l+1]-(learning_rate/np.sqrt(v_w_hat[l]+eps))*(beta1*m_w_hat[l]+(1-beta1)*delw[l+1])
                        #self.b[l+1]=self.b[l+1]-(learning_rate/np.sqrt(v_b_hat[l]+eps))*(beta1*m_b_hat[l]+(1-beta1)*delb[l+1])
                    for l in range(0,len(self.layers)-1):
                        delw[l+1]=np.zeros((self.layers[l+1], self.layers[l]))
                        delb[l+1]=np.zeros((self.layers[l+1],1))
            Y_pred = self.predict(self.X_train_ip)
            mean_loss=np.mean(training_loss)
            train_loss.append(mean_loss)
            accuracy=calc_Accuracy(self.Y_train_ip, Y_pred, self.total_train)
            train_acc.append(accuracy)
            val_accuracy=calc_Accuracy(self.Y_val_ip, self.predict(self.X_val_ip), self.X_val_ip.shape[0])
            val_acc.append(val_accuracy)
            wandb.log({'epoch':epoch,'loss':mean_loss,'training_accuracy':accuracy,'validation_accuracy':val_accuracy})
            #print("Epoch: "+str(epoch)+" Training loss: "+str(np.mean(training_loss))+" Training accuracy: "+str(accuracy(self.Y_train_ip, Y_pred, self.total_train))+" Validation accuracy: "+str(accuracy(self.Y_val_ip, self.predict(self.X_val_ip), self.X_val_ip.shape[0])))


    def adam_minibatch(self,epochs,total_train,learning_rate,batch_size):
        train_loss=[]
        train_acc=[]
        val_acc=[]

        beta1=0.9
        beta2=0.999
        eps=1e-08
        m_w=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(len(self.layers)-1)]
        m_b=[np.zeros((self.layers[l+1],1)) for l in range(len(self.layers)-1)]

        v_w=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(len(self.layers)-1)]
        v_b=[np.zeros((self.layers[l+1],1)) for l in range(len(self.layers)-1)]

        m_w_hat=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(len(self.layers)-1)]
        m_b_hat=[np.zeros((self.layers[l+1],1)) for l in range(len(self.layers)-1)]

        v_w_hat=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(len(self.layers)-1)]
        v_b_hat=[np.zeros((self.layers[l+1],1)) for l in range(len(self.layers)-1)]

        for epoch in range(0,self.max_epochs):
            delw={}
            delb={}
            for l in range(0,len(self.layers)-1):
                delw[l+1]=np.zeros((self.layers[l+1], self.layers[l]))
                delb[l+1]=np.zeros((self.layers[l+1],1))
            points_seen=0
            training_loss=[]
            for i in range(self.total_train):
                h,a,y_hat=self.forward_propagation(self.X_train_ip[:,i].reshape(self.flatten_ip_feat_size,1),self.layers)
                training_loss.append(self.loss_func(self.Y_train_ip[:,i].reshape(self.total_classes,1),y_hat))
                deriv_h,deriv_a=self.deriv_loss_func(self.Y_train_ip[:,i].reshape(self.total_classes,1),y_hat)
                grad_w,grad_b=self.back_propagation3(deriv_a,deriv_h,h,a,self.Y_train_ip[:,i].reshape(self.total_classes,1),self.layers)
                for l in range(0,len(self.layers)-1):
                    delw[l+1]=grad_w[l+1]+delw[l+1]
                    delb[l+1]=grad_b[l+1]+delb[l+1]
                points_seen=points_seen+1
                if points_seen%batch_size==0:
                    for l in range(len(self.layers)-1):
                        m_w[l]=beta1*m_w[l]+(1-beta1)*delw[l+1]
                        m_b[l]=beta1*m_b[l]+(1-beta1)*delb[l+1]
                        v_w[l]=beta2*v_w[l]+(1-beta2)*delw[l+1]**2
                        v_b[l]=beta2*v_b[l]+(1-beta2)*delb[l+1]**2
                        m_w_hat[l]=m_w[l]/(1-beta1**(epoch+1))
                        m_b_hat[l]=m_b[l]/(1-beta1**(epoch+1))
                        v_w_hat[l]=v_w[l]/(1-beta2**(epoch+1))
                        v_b_hat[l]=v_b[l]/(1-beta2**(epoch+1))
                    for l in range(0,len(self.W)):
                        self.W[l+1]=self.W[l+1]-((learning_rate)/(np.sqrt(v_w_hat[l]+eps)))*m_w_hat[l] - (learning_rate*self.weight_decay*self.W[l+1])
                        self.b[l+1]=self.b[l+1]-((learning_rate)/(np.sqrt(v_b_hat[l]+eps)))*m_b_hat[l]
                    for l in range(0,len(self.layers)-1):
                        delw[l+1]=np.zeros((self.layers[l+1], self.layers[l]))
                        delb[l+1]=np.zeros((self.layers[l+1],1))
            Y_pred = self.predict(self.X_train_ip)
            mean_loss=np.mean(training_loss)
            train_loss.append(mean_loss)
            accuracy=calc_Accuracy(self.Y_train_ip, Y_pred, self.total_train)
            train_acc.append(accuracy)
            val_accuracy=calc_Accuracy(self.Y_val_ip, self.predict(self.X_val_ip), self.X_val_ip.shape[0])
            val_acc.append(val_accuracy)
            wandb.log({'epoch':epoch,'loss':mean_loss,'training_accuracy':accuracy,'validation_accuracy':val_accuracy})
            #print("Epoch: "+str(epoch)+" Training loss: "+str(np.mean(training_loss))+" Training accuracy: "+str(accuracy(self.Y_train_ip, Y_pred, self.total_train))+" Validation accuracy: "+str(accuracy(self.Y_val_ip, self.predict(self.X_val_ip), self.X_val_ip.shape[0])))

    def mgd_minibatch(self,epochs,total_train,learning_rate,batch_size):
        train_loss=[]
        train_acc=[]
        val_acc=[]
        beta=0.9
        prev_vw=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(0,len(self.layers)-1)]
        prev_vb=[np.zeros((self.layers[l+1],1)) for l in range(0,len(self.layers)-1)]
        for epoch in range(0,self.max_epochs):
            delw={}
            delb={}
            for l in range(0,len(self.layers)-1):
                delw[l+1]=np.zeros((self.layers[l+1], self.layers[l]))
                delb[l+1]=np.zeros((self.layers[l+1],1))
            points_seen=0
            training_loss=[]
            for i in range(self.total_train):
                W={}
                b={}
                h,a,y_hat=self.forward_propagation(self.X_train_ip[:,i].reshape(self.flatten_ip_feat_size,1),self.layers)
                training_loss.append(self.loss_func(self.Y_train_ip[:,i].reshape(self.total_classes,1),y_hat))
                deriv_h,deriv_a=self.deriv_loss_func(self.Y_train_ip[:,i].reshape(self.total_classes,1),y_hat)
                grad_w,grad_b=self.back_propagation3(deriv_a,deriv_h,h,a,self.Y_train_ip[:,i].reshape(self.total_classes,1),self.layers)
                for l in range(0,len(self.layers)-1):
                    delw[l+1]=grad_w[l+1]+delw[l+1]
                    delb[l+1]=grad_b[l+1]+delb[l+1]
                layers=self.layers
                points_seen=points_seen+1
                if points_seen%batch_size == 0:
                    v_prox=[]
                    b_prox=[]
                    for l in range(0,len(self.W)):
                        v_prox.append(beta*prev_vw[l]+learning_rate*delw[l+1])
                        b_prox.append(beta*prev_vb[l]+learning_rate*delb[l+1])
                    v_w=v_prox
                    v_b=b_prox
                    for l in range(0,len(self.W)):
                        self.W[l+1]=self.W[l+1]-v_w[l]-(learning_rate*self.weight_decay*self.W[l+1])
                        self.b[l+1]=self.b[l+1]-v_b[l]
                    prev_vw=v_w
                    prev_vb=v_b
                    for l in range(0,len(self.layers)-1):
                        delw[l+1]=np.zeros((self.layers[l+1], self.layers[l]))
                        delb[l+1]=np.zeros((self.layers[l+1],1))
            Y_pred = self.predict(self.X_train_ip)
            mean_loss=np.mean(training_loss)
            train_loss.append(mean_loss)
            accuracy=calc_Accuracy(self.Y_train_ip, Y_pred, self.total_train)
            train_acc.append(accuracy)
            val_accuracy=calc_Accuracy(self.Y_val_ip, self.predict(self.X_val_ip), self.X_val_ip.shape[0])
            val_acc.append(val_accuracy)
            wandb.log({'epoch':epoch,'loss':mean_loss,'training_accuracy':accuracy,'validation_accuracy':val_accuracy})
            #print("Epoch: "+str(epoch)+" Training loss: "+str(np.mean(training_loss))+" Training accuracy: "+str(accuracy(self.Y_train_ip, Y_pred, self.total_train))+" Validation accuracy: "+str(accuracy(self.Y_val_ip, self.predict(self.X_val_ip), self.X_val_ip.shape[0])))

    def rmsprop(self,epochs,total_train,learning_rate,batch_size):
        train_loss=[]
        train_acc=[]
        val_acc=[]
        beta=0.99
        eps=1e-8
        v_w=[np.zeros((self.layers[l+1],self.layers[l])) for l in range(len(self.layers)-1)]
        v_b=[np.zeros((self.layers[l+1],1)) for l in range(len(self.layers)-1)]
        for epoch in range(0,self.max_epochs):
            delw={}
            delb={}
            for l in range(0,len(self.layers)-1):
                delw[l+1]=np.zeros((self.layers[l+1], self.layers[l]))
                delb[l+1]=np.zeros((self.layers[l+1],1))
            points_seen=0
            training_loss=[]
            for i in range(0,self.total_train):
                h,a,y_hat=self.forward_propagation(self.X_train_ip[:,i].reshape(self.flatten_ip_feat_size,1),self.layers)
                training_loss.append(self.loss_func(self.Y_train_ip[:,i].reshape(self.total_classes,1),y_hat))
                deriv_h,deriv_a=self.deriv_loss_func(self.Y_train_ip[:,i].reshape(self.total_classes,1),y_hat)
                grad_w,grad_b=self.back_propagation3(deriv_a,deriv_h,h,a,self.Y_train_ip[:,i].reshape(self.total_classes,1),self.layers)
                for l in range(0,len(self.layers)-1):
                    delw[l+1]=grad_w[l+1]+delw[l+1]
                    delb[l+1]=grad_b[l+1]+delb[l+1]
                points_seen=points_seen+1
                if points_seen%batch_size==0:
                    for l in range(0,len(self.layers)-1):
                        v_w[l]=beta*v_w[l]+(1-beta)*delw[l+1]**2
                        v_b[l]=beta*v_b[l]+(1-beta)*delb[l+1]**2
                    for l in range(0,len(self.W)):
                        self.W[l+1]=self.W[l+1]-((learning_rate)/(np.sqrt(v_w[l]+eps)))*delw[l+1] - (learning_rate*self.weight_decay*self.W[l+1])
                        self.b[l+1]=self.b[l+1]-((learning_rate)/(np.sqrt(v_b[l]+eps)))*delb[l+1]
                    for l in range(0,len(self.layers)-1):
                        delw[l+1]=np.zeros((self.layers[l+1], self.layers[l]))
                        delb[l+1]=np.zeros((self.layers[l+1],1))
            Y_pred = self.predict(self.X_train_ip)
            mean_loss=np.mean(training_loss)
            train_loss.append(mean_loss)
            accuracy=calc_Accuracy(self.Y_train_ip, Y_pred, self.total_train)
            train_acc.append(accuracy)
            val_accuracy=calc_Accuracy(self.Y_val_ip, self.predict(self.X_val_ip), self.X_val_ip.shape[0])
            val_acc.append(val_accuracy)
            wandb.log({'epoch':epoch,'loss':mean_loss,'training_accuracy':accuracy,'validation_accuracy':val_accuracy})
            #print("Epoch: "+str(epoch)+" Training loss: "+str(np.mean(training_loss))+" Training accuracy: "+str(accuracy(self.Y_train_ip, Y_pred, self.total_train))+" Validation accuracy: "+str(accuracy(self.Y_val_ip, self.predict(self.X_val_ip), self.X_val_ip.shape[0])))
   
    
    def predict(self,X):
            Y_pred = [] 
            H,A,Y_hat=self.forward_propagation(X,self.layers)
            return Y_hat

    def test(self,X_test,Y_test):
        Y_pred=self.predict(self.X_test_ip)
        test_accuracy=calc_Accuracy(self.Y_test_ip,Y_pred,self.X_test_ip.shape[0])
        # print(test_accuracy)
        class_names=[i for i in range(0,10)]
        # print(self.Y_test_ip.shape)
        # print(Y_pred.shape)
        Y_pred_val=np.argmax(Y_pred.T,axis=1)
        Y_test_val=np.argmax(self.Y_test_ip.T,axis=1)
        # print(Y_pred_val.shape)
        # print(Y_test_val.shape)
        # print(Y_pred_val.shape)
        # print(self.Y_test_ip.shape)
        # print(Y_test.shape)
        cm = wandb.sklearn.confusion_matrix(
                    Y_test_val,
                    Y_pred_val,
                    class_names)
        wandb.log({"conf_mat": cm})
        return test_accuracy
