import streamlit as st
import tensorflow as tf
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.datasets import imdb


model = tf.keras.models.load_model('sentiment_model.h5')
word_index = imdb.get_word_index()


def decode_review(text):
    words = text.lower().split()
    # Map words to ID, using 2 for unknown words
    tokenized = [word_index.get(w, 2) + 3 for w in words] 
    return pad_sequences([tokenized], maxlen=200)

st.title("Sentiment Analysis (LSTM)")
st.write("Enter a movie review to predict its sentiment.")

user_input = st.text_area("Review Text:") [cite: 53]

if st.button("Predict"):
    if user_input:
        processed_input = decode_review(user_input)
        prediction = model.predict(processed_input)[0][0]
        
        
        sentiment = "Positive" if prediction > 0.5 else "Negative"
        st.subheader(f"Sentiment: {sentiment}")
        st.write(f"Confidence Score: {prediction:.2f}")
    else:
        st.write("Please enter some text.")
