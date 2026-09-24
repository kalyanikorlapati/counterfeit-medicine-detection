import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

os.makedirs("results", exist_ok=True)

# Load models
text_model = joblib.load("models/text_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

image_model = YOLO(
    "runs/classify/results/image_classification-2/weights/best.pt"
)

# Load test data
test_df = pd.read_csv("results/test_ocr.csv")
test_df["text"] = test_df["text"].fillna("")

# Text probabilities
X_text = vectorizer.transform(test_df["text"])
text_prob = text_model.predict_proba(X_text)

text_classes = list(text_model.classes_)
text_prob_df = pd.DataFrame(
    text_prob,
    columns=text_classes
)[["Fake", "Real"]]

# Image probabilities
image_prob = []

for _, row in test_df.iterrows():

    image_path = (
        f"dataset/dataset/test/{row['label']}/{row['filename']}"
    )

    result = image_model.predict(image_path, verbose=False)[0]

    probs = result.probs.data.cpu().numpy()
    names = result.names

    fake_index = [i for i, name in names.items() if name == "Fake"][0]
    real_index = [i for i, name in names.items() if name == "Real"][0]

    image_prob.append([
        probs[fake_index],
        probs[real_index]
    ])

image_prob_df = pd.DataFrame(
    image_prob,
    columns=["Fake", "Real"]
)

# 50% Image + 50% Text
fusion_prob = (
    0.5 * image_prob_df.values +
    0.5 * text_prob_df.values
)

final_pred = [
    "Fake" if p[0] > p[1] else "Real"
    for p in fusion_prob
]

y_true = test_df["label"]

# Results
accuracy = accuracy_score(y_true, final_pred)

print("\nMultimodal Accuracy:", accuracy)

print("\nClassification Report:")
print(classification_report(y_true, final_pred))

# Confusion matrix
cm = confusion_matrix(
    y_true,
    final_pred,
    labels=["Fake", "Real"]
)

print("\nConfusion Matrix:")
print(cm)

disp = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["Fake", "Real"]
)

disp.plot()
plt.title("Multimodal Fusion Confusion Matrix")
plt.savefig("results/multimodal_confusion_matrix.png")
plt.close()

# Save predictions
prediction_df = test_df[["filename", "label"]].copy()
prediction_df["predicted_label"] = final_pred

prediction_df.to_csv(
    "results/multimodal_predictions.csv",
    index=False
)

print("\nSaved:")
print("results/multimodal_confusion_matrix.png")
print("results/multimodal_predictions.csv")