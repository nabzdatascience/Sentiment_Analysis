
import pandas as pd
import re
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
import joblib
import tkinter as tk
from tkinter import messagebox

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
y = data['Liked']

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train the model (Random Forest) with best parameters found by GridSearchCV
model = RandomForestClassifier(n_estimators=150, max_depth=None, min_samples_split=2, min_samples_leaf=1, random_state=42)
model.fit(X_train, y_train)

# Evaluate the model
y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)
print(f"Accuracy: {accuracy:.2f}")

# Save the model
joblib.dump(model, 'Restaurant_review_model_rf.pkl')


