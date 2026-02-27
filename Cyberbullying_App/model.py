import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

# download resources if not present (quiet to prevent verbose output)
nltk.download('stopwords', quiet=True)

# load data


def load_and_train():
    df = pd.read_csv('data.csv')
    # preprocessing
    stop_words = set(stopwords.words('english'))

    def preprocess(text):
        text = text.lower()
        text = re.sub(r"[^a-z0-9\s]", '', text)
        tokens = text.split()
        tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
        return ' '.join(tokens)

    df['processed'] = df['text'].astype(str).apply(preprocess)

    vectorizer = TfidfVectorizer(max_features=100)
    X = vectorizer.fit_transform(df['processed'])
    y = df['label']

    model = LogisticRegression(max_iter=1000)
    model.fit(X, y)
    return vectorizer, model

# train on import
vectorizer, clf = load_and_train()


def predict_text(input_text):
    text = input_text.lower()
    text = re.sub(r"[^a-z0-9\s]", '', text)
    tokens = text.split()
    stop_words = set(stopwords.words('english'))
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
    processed = ' '.join(tokens)
    vec = vectorizer.transform([processed])
    # get predicted probability for class 1 (cyberbullying)
    if hasattr(clf, 'predict_proba'):
        proba = clf.predict_proba(vec)[0][1]
    else:
        # fallback: use predict as 0.0 or 1.0
        pred = clf.predict(vec)[0]
        proba = 1.0 if pred == 1 else 0.0

    label = "Cyberbullying" if proba >= 0.5 else "Not Cyberbullying"
    # return both label and probability
    return label, float(proba)
