import keras
from keras.models import Model
from keras.layers import Input,Dense,LSTM,Embedding,Dropout,add
from data_gen import data_generator

from keras.src.legacy.preprocessing.text import Tokenizer
import re
import pickle 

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
            caption = re.sub(r'[^a-zA-Z ]', ' ', caption)
            caption = re.sub(r'\s+', ' ', caption)  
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
def get_maxLength():
    return max_length

pickle.dump(
    tokenizer,
    open("models/tokenizer.pkl", "wb")
)


features = pickle.load(open("features/features.pkl","rb"))
print("Features loaded successfully")


image_ids = list(captions_mapping.keys())
split = int(len(image_ids)*0.9)
train = image_ids[:split]
test = image_ids[split:]

# print("Training images",len(train))
# print("Testing images",len(test))


inputs1 = Input(shape=(2048,))
fe1 = Dropout(0.4)(inputs1)
fe2 = Dense(256,activation='relu')(fe1)

inputs2 = Input(shape=(max_length,))
se1 = Embedding(vocab_size,256,mask_zero=True)(inputs2)
se2 = Dropout(0.4)(se1)
se3 = LSTM(256)(se2)

decoder1 = add([fe2,se3])
decoder2 = Dense(256,activation='relu')(decoder1)

outputs = Dense(vocab_size,activation='softmax')(decoder2)


model = Model(
    inputs=[inputs1,inputs2],
    outputs=outputs
)

model.compile(
    loss='categorical_crossentropy',
    optimizer='adam'
)

# print(model.summary())

epochs = 10
batch_size = 32
steps = len(train) // batch_size

generator = data_generator(train,captions_mapping,features,tokenizer,
                           max_length,vocab_size,batch_size)

model.fit(generator,epochs=epochs,steps_per_epoch=steps,verbose=1)

model.save("models/image_caption_model.keras")
print("Model saved successfully")