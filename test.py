import cv2
import numpy as np
import matplotlib.pyplot as plt

from tensorflow.keras.models import load_model

model = load_model("Bone.h5")

classes = [
    "fracture",
    "normal"
]

classes.sort()

image_path = "Dataset/fracture.jpg"
image = cv2.imread(image_path)


if image is None:
    print("image is not found")
    exit()
    
img_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
plt.imshow(img_rgb)
plt.axis("off")
plt.show()
 
# img process
image = cv2.resize(image,(128,128))
image = image/255

image = np.reshape(image,(1,128,128,3))

# predict
pred = model.predict(image)
class_index = np.argmax(pred)

con = np.max(pred)

print("Prediction:",classes[class_index])
print("confidence:",float(con))






