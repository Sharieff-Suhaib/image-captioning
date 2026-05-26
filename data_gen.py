import numpy as np
from keras.preprocessing.sequence import pad_sequences
from keras.utils import to_categorical

def data_generator(data_keys,captions_mapping,features,tokenizer,
                   max_length,vocab_size,batch_size):
    X1,X2,y = [],[],[]
    n = 0
    while True:
        for key in data_keys:
            n += 1
            captions = captions_mapping[key]

            for caption in captions:
                seq = tokenizer.texts_to_sequences([caption])[0]

                for i in range(1,len(seq)):
                    in_seq = seq[:i]
                    out_seq = seq[i]

                    in_seq = pad_sequences([in_seq],maxlen=max_length)[0]
                    out_seq = to_categorical([out_seq],num_classes=vocab_size)[0]

                    X1.append(features[key][0])
                    X2.append(in_seq)
                    y.append(out_seq)
            
            if n == batch_size:
                yield (
                    (np.array(X1), np.array(X2)),
                    np.array(y)
                )
                X1, X2, y = [], [], []
                n = 0
