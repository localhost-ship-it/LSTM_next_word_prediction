#import libraries and load model
import streamlit as st
import tensorflow as tf
import numpy as np
#from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences
from keras.models import load_model

#load the pretrained LSTM model
model = load_model(r"C:\Users\Localhost\Documents\Personal\Python\annclassification\LSTM_RNN\lstm_word_prediction_model.h5")
#model.summary()

#load the tokenizer
import pickle
with open(r"C:\Users\Localhost\Documents\Personal\Python\annclassification\LSTM_RNN\tokenizer.pickle", "rb") as handle:
    tokenizer = pickle.load(handle)

#helper function to predict the next word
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

#streamlit app for next word prediction
st.title("LSTM-based Next Word Prediction")
input_text = st.text_area("Enter Seed Text", "Type your text here...")

if st.button("Predict Next Word"):
    max_sequence_len = model.input_shape[1] + 1
    next_word = predict_next_word(model, tokenizer, input_text, max_sequence_len)
    st.write(f'Predicted Next Word: **{next_word}**')

