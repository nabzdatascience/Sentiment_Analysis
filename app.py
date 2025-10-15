
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from wordcloud import WordCloud
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

# Load the model
model = joblib.load('Restaurant_review_model_rf.pkl')

# Load the CountVectorizer
cv = joblib.load('CountVectorizer.pkl')

# Load the data
data = pd.read_csv('Restaurant_Reviews.tsv', sep='\t')

# Preprocess the data
ps = PorterStemmer()
custom_stopwords = {'don', "don't", 'ain', 'aren', "aren't", 'couldn', "couldn't", 'didn', "didn't", 'doesn', "doesn't", 'hadn', "hadn't", 'hasn', "hasn't", 'haven', "haven't", 'isn', "isn't", 'ma', 'mightn', "mightn't", 'mustn', "mustn't", 'needn', "needn't", 'shan', "shan't", 'no', 'nor', 'not', 'shouldn', "shouldn't", 'wasn', "wasn't", 'weren', "weren't", 'won', "won't", 'would', "wouldn't"}
stop_words = set(stopwords.words('english')).difference(custom_stopwords)

def preprocess_text(text):
    try:
        review = re.sub(r'[^a-zA-Z\s]', ' ', text)
        review = review.lower()
        review = review.split()
        review = [ps.stem(word) for word in review if word not in stop_words]
        review = ' '.join(review)
        return review
    except AttributeError as e:
        print("Error: Input is not a string.")
        return ''
    except Exception as e:
        print("An unexpected error occurred:", e)
        return ''

# Function to generate word cloud
def generate_wordcloud(text, title):
    wordcloud = WordCloud(width=800, height=400, background_color='white').generate(text)
    return wordcloud

# Streamlit app
st.title("Restaurant Review Sentiment Analysis")

# User input
review = st.text_area("Enter a restaurant review:")

if st.button("Analyze"):
    if review:
        # Preprocess the review
        processed_review = preprocess_text(review)

        # Transform the processed review using CountVectorizer
        review_vector = cv.transform([processed_review])

        # Predict sentiment
        prediction = model.predict(review_vector)

        # Display sentiment
        if prediction[0] == 1:
            st.write("Positive Review")
        else:
            st.write("Negative Review")

        # Display word clouds for positive and negative reviews
        st.subheader("Word Clouds")
        positive_reviews = ' '.join(data[data['Liked'] == 1]['Review'].apply(preprocess_text))
        negative_reviews = ' '.join(data[data['Liked'] == 0]['Review'].apply(preprocess_text))

        positive_wordcloud = generate_wordcloud(positive_reviews, "Positive Reviews Wordcloud")
        negative_wordcloud = generate_wordcloud(negative_reviews, "Negative Reviews Wordcloud")

        st.image(positive_wordcloud.to_array(), caption="Positive Reviews Wordcloud")
        st.image(negative_wordcloud.to_array(), caption="Negative Reviews Wordcloud")

    else:
        st.write("Please enter a review to analyze.")







