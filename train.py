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

with open(captions_path,'r') as file:
    next(file)

    for line in file:
        tokens = line.strip().split(',')
        image_name = tokens[0]
        caption = " ".join(tokens[1:])
        image_id = image_name.split('.')[0]

        if image_id not in captions_mapping:
            captions_mapping[image_id] = []
        captions_mapping[image_id].append(caption)

# print(list(captions_mapping.items())[:2])


def clean_captions(mapping):
    
    for image_id,caption_list in mapping.items():

        for i in range(len(caption_list)):
            caption = caption_list[i]

            caption = caption.lower()
            caption = caption.replace('[^A-Za-z]',' ')
            caption = caption.replace('\s+',' ')
            caption = caption.strip()
            
            caption = 'startseq ' + caption + ' endseq'
            caption_list[i] = caption
clean_captions(captions_mapping)
# print(captions_mapping['1000268201_693b08cb0e'])


all_captions = []

for key in captions_mapping:

    for caption in captions_mapping[key]:
        all_captions.append(caption)


tokenizer = Tokenizer()
tokenizer.fit_on_texts(all_captions)

vocab_size = len(tokenizer.word_index) + 1
# print(vocab_size)

max_length = max(len(caption.split()) for caption in all_captions)
# print(max_length)