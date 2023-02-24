from keras.datasets import fashion_mnist
import numpy as np
import wandb
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec



wandb.init(project="CS6910_Assignment_1",name="question1")

(trainX,trainY), (testX, testY) = fashion_mnist.load_data()


labels=list(np.arange(0,10,1))
images= []
labels_list = []

for label in labels:
    itemidx = np.argmax(trainY==label)
    image = trainX[itemidx,:,:]
    images.append(image)
    labels_list.append("Class "+str(label))
 
 
wandb.log({"question1": [wandb.Image(fig, caption=caption) for fig,caption in zip(images,labels_list)]})
wandb.finish()
