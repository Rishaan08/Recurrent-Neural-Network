import streamlit as st
import numpy as np
import pickle
import sys, types
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.layers import LSTM

#Compatible LSTM (strip unsupported args)
class CompatibleLSTM(LSTM):
    def __init__(self, *args, **kwargs):
        kwargs.pop("time_major", None)  
        super().__init__(*args, **kwargs)

#Fake old keras.src modules so pickle can resolve
keras_src = types.ModuleType("keras.src")
keras_src.preprocessing = types.ModuleType("keras.src.preprocessing")
keras_src.preprocessing.text = types.ModuleType("keras.src.preprocessing.text")
keras_src.preprocessing.text.Tokenizer = Tokenizer

# Register in sys.modules
sys.modules["keras.src"] = keras_src
sys.modules["keras.src.preprocessing"] = keras_src.preprocessing
sys.modules["keras.src.preprocessing.text"] = keras_src.preprocessing.text

#Load model (.h5 format) with custom LSTM
model = load_model("next_word_model.h5", custom_objects={"LSTM": CompatibleLSTM})

#Load tokenizer from pickle
with open("tokenizer.pickle", "rb") as handle:
    tokenizer = pickle.load(handle)

#Function to predict the next word
def predict_next_word(model, tokenizer, text, max_sequence_len):
    token_list = tokenizer.texts_to_sequences([text])[0]
    if len(token_list) >= max_sequence_len:
        token_list = token_list[-(max_sequence_len - 1):]
    token_list = pad_sequences([token_list], maxlen=max_sequence_len - 1, padding="pre")
    predicted = model.predict(token_list, verbose=0)
    predicted_word_index = np.argmax(predicted, axis=1)[0]
    for word, index in tokenizer.word_index.items():
        if index == predicted_word_index:
            return word
    return None

#Streamlit app
st.title("Next Word Prediction using LSTM")
input_text = st.text_input("Enter a sequence of words:", "To be, or not to be")
if st.button("Predict Next Word"):
    max_sequence_len = model.input_shape[1] + 1
    next_word = predict_next_word(model, tokenizer, input_text, max_sequence_len)

    if next_word:
        st.write(f"**Next word predicted:** {next_word}")
    else:
        st.write("⚠️ No prediction could be made. Try another input.")