import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
import joblib
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer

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

data['processed_text'] = data['Review'].apply(preprocess_text)

# Extract features and labels
cv = CountVectorizer(max_features=1500)
corpus = data['processed_text'].tolist()
X = cv.fit_transform(corpus).toarray()

# Save the CountVectorizer
joblib.dump(cv, 'CountVectorizer.pkl')
