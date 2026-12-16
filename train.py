
import pandas as pd
import os
import joblib

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

from src.preprocessing import clean_text



fake = pd.read_csv("dataset/Fake.csv")
real = pd.read_csv("dataset/True.csv")


fake["label"] = 1
real["label"] = 0


data = pd.concat([fake, real], ignore_index=True)


data["title"] = data["title"].fillna("")
data["text"] = data["text"].fillna("")


data["content"] = data["title"] + " " + data["text"]


data = data.drop_duplicates(subset=["content"])


data["content"] = data["content"].apply(clean_text)


data = data[data["content"].str.len() > 0]

X = data["content"]
y = data["label"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

model = Pipeline([
    ("tfidf", TfidfVectorizer(
        max_features=50000,
        ngram_range=(1, 2),
        min_df=2
    )),
    ("classifier", LogisticRegression(
        max_iter=1000
    ))
])


print("Training model...")
model.fit(X_train, y_train)


predictions = model.predict(X_test)

print("\nClassification Report:")
print(classification_report(y_test, predictions))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, predictions))


os.makedirs("models", exist_ok=True)

joblib.dump(model, "models/fake_news_model.pkl")

print("\nModel saved successfully!")
