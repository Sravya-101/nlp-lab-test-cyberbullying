# Cyberbullying Detection App

## Problem Statement
Online communication can lead to cyberbullying, which harms individuals emotionally and psychologically. This project aims to automatically detect cyberbullying content in text using Natural Language Processing (NLP).

## Model Used
The system uses TF-IDF vectorization to convert text into numerical features and a Logistic Regression classifier to predict whether a message contains cyberbullying.

## How It Works
1. User enters a piece of text in the Streamlit interface.
2. The text is preprocessed (lowercased, cleaned, tokenized, stopwords removed, lemmatized).
3. A TF-IDF vectorizer transforms the text.
4. A trained Logistic Regression model classifies it as `Cyberbullying` or `Not Cyberbullying`.

## Societal Relevance
Automatic detection helps moderators and platforms identify and mitigate harmful content quickly, protecting users from abuse and reducing mental health impacts.

## Limitation
The model is trained on a small, synthetic dataset; performance may degrade on real-world data and it may miss context or sarcasm.

## Running the App
Install dependencies from `requirements.txt` and start the interface with:

```
streamlit run app.py
```
