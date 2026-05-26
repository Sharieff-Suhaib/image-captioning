import pickle
import numpy as np
import keras
from keras.models import Model
from keras.models import load_model
from keras.applications.inception_v3 import InceptionV3
from keras.applications.inception_v3 import preprocess_input
# from train_caption_model import get_maxLength
from keras.preprocessing.image import load_img, img_to_array
from keras.preprocessing.sequence import pad_sequences

caption_model = load_model("models/image_caption_model.keras")

tokenizer = pickle.load(
    open("models/tokenizer.pkl", "rb")
)

base_model = InceptionV3(weights='imagenet')

feature_extractor = Model(
    inputs=base_model.input,
    outputs=base_model.layers[-2].output
)

max_length = 38


def idx_to_word(integer, tokenizer):

    for word, index in tokenizer.word_index.items():
        if index == integer:
            return word

    return None



def extract_features(image_path):

    image = load_img(image_path,target_size=(299, 299))
    image = img_to_array(image)
    image = np.expand_dims(image, axis=0)
    image = preprocess_input(image)
    feature = feature_extractor.predict(image,verbose=0)
    return feature


def predict_cap(model,image_feature,tokenizer,max_length):
    in_text = 'startseq'
    
    for i in range(max_length):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = pad_sequences([sequence],maxlen=max_length)

        yhat = model.predict([image_feature,sequence],verbose=0)
        yhat = np.argmax(yhat)

        word = idx_to_word(yhat,tokenizer)

        if word is None:
            break

        in_text += ' ' + word

        if word == 'endseq':
            break

    return in_text

# image_path = "./dataset/Images/3737492755_bcfb800ed1.jpg"
image_path = "girl.jpg"

feature = extract_features(image_path)

caption = predict_cap(
    caption_model,
    feature,
    tokenizer,
    max_length
)

print("\nGenerated Caption:\n")

print(caption)
