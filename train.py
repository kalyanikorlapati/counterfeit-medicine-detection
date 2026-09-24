import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
import joblib

train = pd.read_csv("results/train_ocr.csv")
val = pd.read_csv("results/val_ocr.csv")
test = pd.read_csv("results/test_ocr.csv")

train["text"] = train["text"].fillna("")
val["text"] = val["text"].fillna("")
test["text"] = test["text"].fillna("")

vectorizer = TfidfVectorizer(max_features=1000)

X_train = vectorizer.fit_transform(train["text"])
X_val = vectorizer.transform(val["text"])
X_test = vectorizer.transform(test["text"])

y_train = train["label"]
y_val = val["label"]
y_test = test["label"]

model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

val_pred = model.predict(X_val)
test_pred = model.predict(X_test)

print("Validation Accuracy:", accuracy_score(y_val, val_pred))
print("Test Accuracy:", accuracy_score(y_test, test_pred))

print("\nTest Classification Report:")
print(classification_report(y_test, test_pred))

joblib.dump(vectorizer, "models/tfidf_vectorizer.pkl")
joblib.dump(model, "models/text_model.pkl")

print("Text model training completed!")