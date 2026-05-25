import os
import numpy as np
import pandas as pd
import keras
import tensorflow as tf

from keras.applications.inception_v3 import InceptionV3
from keras.applications.inception_v3 import preprocess_input

from keras.preprocessing.image import load_img,img_to_array
from keras.src.legacy.preprocessing.text import Tokenizer
from keras.preprocessing.sequence import pad_sequences

from keras.models import Model
from keras.layers import Input,Dense,LSTM,Embedding,Dropout,add

captions_path = "dataset/captions.txt"
captions_mapping = {}

