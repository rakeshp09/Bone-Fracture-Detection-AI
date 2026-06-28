import cv2           
import os            
import pickle        
import numpy as np

 
dataset_dir = os.path.join(os.getcwd(),'Dataset')    # connect images to cwd


data_dir = os.path.join(os.getcwd(),'array')


os.makedirs(data_dir,exist_ok=True) 
    
image_data = []    
labels = []  

classes = os.listdir(dataset_dir)   
classes.sort()

label_map = {cls:idx for idx,cls in enumerate(classes)}  
  
print("label_map:",label_map)

for cls in classes:
    class_path = os.path.join(dataset_dir,cls)  
    
    
    if not os.path.isdir(class_path):                
        continue
    
    for file in os.listdir(class_path):                                                                                                                                                                                                
                                                           
        img_path = os.path.join(class_path,file)            
        
        image = cv2.imread(img_path)
        
        if image is None:
            continue
        
        image = cv2.resize(image,(128,128))
        
        image = image/255
        
        image_data.append(image)
        labels.append(label_map[cls])
        
        
# convert to array
image_data=np.array(image_data,dtype="float32")
labels = np.array(labels)

print("image_shape:",image_data.shape)
print("labels_shape",labels.shape)


# save pickle in folder
with open(os.path.join(data_dir,"images.p"),'wb') as f:
    pickle.dump(image_data,f)
    
with open(os.path.join(data_dir,"labels.p"),'wb') as f:
    pickle.dump(labels,f)
    
    
print("datset processed and save")
        

    




