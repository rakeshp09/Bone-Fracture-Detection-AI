import pickle
import numpy as np
import cv2
import os

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import MaxPooling2D
from tensorflow.keras.layers import Conv2D
from tensorflow.keras.layers import Flatten,Dense,Dropout

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.utils import to_categorical

from sklearn.model_selection import train_test_split
from tensorflow.keras.callbacks import EarlyStopping


#data load

with open("array/images.p","rb") as f:
    X = pickle.load(f)  #input
with open("array/labels.p","rb") as f:
    y = pickle.load(f)   #output
    
print("dataset Loader")
print("X_shape",X.shape)
print("y_shape",y.shape)

# train  test split
X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

# to_categorical

num_classes = len(np.unique(y))

y_train = to_categorical(y_train,num_classes)
y_test = to_categorical(y_test,num_classes)

# cnn model

model = Sequential([
    
    Conv2D(32,(3,3),activation ="relu",input_shape = (128,128,3)),
    MaxPooling2D(pool_size = (2,2)),
    
    Conv2D(64, kernel_size=(3,3), activation="relu"),
    MaxPooling2D(pool_size=(2,2)),
    
    Conv2D(128, kernel_size=(3,3), activation="relu"),
    MaxPooling2D(pool_size=(2,2)),
    
    Flatten(),
    Dense(256, activation="relu"),
    Dropout(0.5),                         #  off the neurons   0.5 means 50 percent of neurons off in hidden layer
    Dense(num_classes, activation="softmax")
    
    ])

model.compile(optimizer=Adam(learning_rate=0.001),loss = 'categorical_crossentropy',metrics=["accuracy"])

#early stopping
early_s = EarlyStopping(monitor = "val_loss",patience = 2,restore_best_weights = True)

model.fit(X_train,y_train,validation_data=(X_test,y_test),epochs=20,batch_size = 32,callbacks=[early_s])

model.save("Bone.h5")
print("model saved..")