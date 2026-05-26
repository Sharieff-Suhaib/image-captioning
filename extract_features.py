import os
import numpy as np
import pandas as pd
import keras
import tensorflow as tf

from keras.applications.inception_v3 import InceptionV3
from keras.applications.inception_v3 import preprocess_input

from keras.preprocessing.image import load_img,img_to_array

from keras.models import Model


import re
from tqdm import tqdm
import pickle 


base_model = InceptionV3(weights='imagenet')

model = Model(
    base_model.input,
    base_model.layers[-2].output
)

# print(model.summary())


image_folder = "dataset/Images"
features = {}

for image_name in tqdm(os.listdir(image_folder)):
    image_path = os.path.join(image_folder,image_name)
    image = load_img(image_path,target_size=(299,299))

    image = img_to_array(image)
    image = np.expand_dims(image,axis=0)
    image = preprocess_input(image)

    feature = model.predict(image,verbose=0)
    image_id = image_name.split('.')[0]
    features[image_id] = feature

os.makedirs("features", exist_ok=True)
pickle.dump(features, open("features/features.pkl", "wb"))

print("Features save successfully")