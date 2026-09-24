import joblib
import pandas as pd

# Load trained text model and TF-IDF
model = joblib.load("models/text_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

# Load test OCR data
df = pd.read_csv("results/test_ocr.csv")
df["text"] = df["text"].fillna("")

feature_names = vectorizer.get_feature_names_out()

# Select one sample
sample = df.iloc[0]

text = sample["text"]
actual = sample["label"]

X = vectorizer.transform([text])

prediction = model.predict(X)[0]

# Get TF-IDF importance
values = X.toarray()[0]

important_words = []

for index, value in enumerate(values):
    if value > 0:
        important_words.append(
            (feature_names[index], value)
        )

important_words.sort(
    key=lambda x: x[1],
    reverse=True
)

print("Actual Label:", actual)
print("Predicted Label:", prediction)

print("\nImportant OCR Words:")

for word, score in important_words[:10]:
    print(f"{word}: {score:.4f}")