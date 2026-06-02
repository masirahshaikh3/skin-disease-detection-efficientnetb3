import numpy as np

from tensorflow.keras.preprocessing import image

from tensorflow.keras.applications.efficientnet import preprocess_input



def preprocess_image(img_path,target_size=(380,380)):

 img=image.load_img(img_path,target_size=target_size)

 img_array=image.img_to_array(img)

 img_array=preprocess_input(img_array)

 img_array=np.expand_dims(img_array,axis=0)

 return img_array