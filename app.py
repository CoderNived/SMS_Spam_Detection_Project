import streamlit as st
import pickle
import nltk
import string
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer

# Load saved vectorizer and model
tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

# Initialize stemmer
ps = PorterStemmer()

def transform_text(text):
    text = text.lower()
    text = nltk.word_tokenize(text)
    text = [i for i in text if i.isalnum()]
    text = [ps.stem(i) for i in text if i not in stopwords.words('english') and i not in string.punctuation]
    return " ".join(text)

# Streamlit UI
st.title("📧 Email/SMS Spam Classifier")
input_sms = st.text_input("Enter the message")

if st.button("Predict"):
    # 1. Preprocess
    transformed_sms = transform_text(input_sms)

    # 2. Vectorize
    vector_input = tfidf.transform([transformed_sms]).toarray()

    # 3. Predict
    result = model.predict(vector_input)

    # 4. Display
    if result[0] == 1:
        st.header("🚨 Spam")
    else:
        st.header("✅ Not Spam")
