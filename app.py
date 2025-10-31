import streamlit as st
import pickle
import string
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
ps = PorterStemmer()

tfidf = pickle.load(open('vectorizer.pkl', 'rb'))
model = pickle.load(open('model.pkl', 'rb'))

def transform_text(text):
  text = text.lower()
  text = nltk.word_tokenize(text)

  y = []
  for i in text:
      if i not in stopwords.words('english') and i not in string.punctuation and i.isalnum():
          y.append(ps.stem(i))
  return " ".join(y)
st.title("Spam Detector")

input_sms = st.text_area("Enter the messege")
if st.button('Predict'):
   #1.Preprocess
    transformed_sms = transform_text(input_sms)
    #2.Vectorize
    vector_input = tfidf.transform([transformed_sms])
    #3.Predict
    result = model.predict(vector_input)[0]
    #4.Display
    if result == 1:
        st.header("spam")
    else:
        st.header("Not Spam")
