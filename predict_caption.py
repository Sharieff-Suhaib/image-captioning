import pickle
import numpy as np
import keras
from keras.models import Model
from keras.applications.inception_v3 import InceptionV3
from keras.applications.inception_v3 import preprocess_input

from keras.preprocessing.image import load_img, img_to_array
from keras.preprocessing.sequence import pad_sequences
