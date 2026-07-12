#Step 1: Import all the libraries and load the model
import numpy as np
import tensorflow as tf
import tensorflow_datasets as tfds


#Load the imdb dataset and word index 
word_index = tf.keras.datasets.imdb.get_word_index()
reverse_word_index = {value: key for key, value in word_index.items()}

#Load the pre-trained model with ReLu activation
model = tf.keras.models.load_model('simple_rnn_imdb.h5')

#Step 2: Helper Functions
#Functions to decode reviews
def decode_review(encoded_review):
    return ' '.join([reverse_word_index.get(i - 3,'?') for i in encoded_review])

#Function to preprocess user input
def preprocess_text(text):
    words = text.lower().split()
    encode_review = [word_index.get(word, 2) + 3 for word in words]
    padded_review = tf.keras.preprocessing.sequence.pad_sequences([encode_review], maxlen=500)
    return padded_review

#Step 3: Prediction Function
def predict_sentiment(review):
    preprocessed_input = preprocess_text(review)

    prediction =model.predict(preprocessed_input)
    sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'
    return sentiment, prediction[0][0]

#Stramlit App
import streamlit as st
st.title('IMDB Movie Review Sentiment Analysis')
st.write('Enter a movie review to classify it as positive or negative')

#User Input
user_input = st.text_area('Movie Review')

if st.button('Classify'):
    preprocessed_input = preprocess_text(user_input)

    #Make Prediction
    prediction = model.predict(preprocessed_input)
    sentiment = 'Positive' if prediction[0][0] > 0.5 else 'Negative'

    #Display the result
    st.write(f'Sentiment: {sentiment}')
    st.write(f'Prediction Score: {prediction[0][0]}')
else:
    st.write('Please enter a movie review')
