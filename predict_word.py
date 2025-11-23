
#data collection 
import nltk
#nltk.download('gutenberg')

from nltk.corpus import gutenberg
import pandas as pd

#load the dataset
data = gutenberg.raw('shakespeare-hamlet.txt')

#save the data to a text file
with open(r"C:\Users\Localhost\Documents\Personal\Python\annclassification\LSTM_RNN\hamlet.txt", "w") as file:
    file.write(data)


#data preprocessing
import numpy as np
from tensorflow.keras.preprocessing.text import Tokenizer 
from tensorflow.keras.preprocessing.sequence import pad_sequences
from sklearn.model_selection import train_test_split

#load the text data
with open(r"C:\Users\Localhost\Documents\Personal\Python\annclassification\LSTM_RNN\hamlet.txt", "r") as file:
    text = file.read().lower()

#tokenization
tokenizer = Tokenizer()
tokenizer.fit_on_texts([text])
total_words = len(tokenizer.word_index) + 1 #+1 bcz index starts with 0
print(f'Total words: {total_words}')

#create input sequences and corresponding labels
input_sequences = []
for line in text.split('\n'):
    token_list = tokenizer.texts_to_sequences([line])[0] #convert each line to a sequence of tokens
    for i in range(1, len(token_list)):
        n_gram_sequence = token_list[:i+1]
        input_sequences.append(n_gram_sequence)
    
#print(f'input sequences: {(input_sequences)}')

#pad the sequences
max_sequence_len = max([len(x) for x in input_sequences])
input_sequences = pad_sequences(input_sequences, maxlen=max_sequence_len, padding='pre')
print(f'Padded input sequences: {input_sequences}')

#create predictors and labels
import tensorflow as tf
x,y = input_sequences[:,:-1], input_sequences[:,-1] #last word is the label in y while rest are predictors in x
y = tf.keras.utils.to_categorical(y, num_classes=total_words)
#print(f'Predictors: {x}')
#print(f'Labels: {y}')

#split the data into training and testing sets
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2)

#Training the LSTM model
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout

#define the model
model = Sequential()
model.add(Embedding(total_words, 100, input_length=max_sequence_len-1)) #100 is the dimension of embedding vector
model.add(LSTM(150, return_sequences=True))
model.add(Dropout(0.2))  #to disable 20% of neurons to prevent overfitting
model.add(LSTM(100))
model.add(Dense(total_words, activation='softmax')) #output layer
#softmax is used for multi-class classification as here we have multiple words to predict, othwise for binary classification we use sigmoid

#compile the model
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy'])
model.build(input_shape=(None, max_sequence_len-1))
#categorical_crossentropy is used for multi-class classification
model.summary()

#we can add early stopping callback here if needed
#train the model
history = model.fit(x_train, y_train, epochs=100, batch_size=64, validation_data=(x_test, y_test))


def predict_next_word(model, tokenizer, seed_text, max_sequence_len):
    
    token_list = tokenizer.texts_to_sequences([seed_text])[0]
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len-1):] #consider only last max_sequence_len-1 tokens
    
    token_list = pad_sequences([token_list], maxlen=max_sequence_len-1, padding='pre')
    predicted = model.predict(token_list, verbose=0)
    predicted_word_index = np.argmax(predicted, axis=1)[0]
        
    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            #seed_text += " " + word
            return word
    return "NA"


#example usage
seed_text = "to be or not to be"
max_sequence_len = model.input_shape[1] + 1
next_word = predict_next_word(model, tokenizer, seed_text, max_sequence_len)
print(f'Seed text: "{seed_text}" --> Predicted next word: "{next_word}"')

#save the model
model.save('lstm_word_prediction_model.h5')

#save the tokenizer
import pickle
with open('tokenizer.pickle', 'wb') as handle:
    pickle.dump(tokenizer, handle, protocol=pickle.HIGHEST_PROTOCOL)

