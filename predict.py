import cv2
import joblib
from ultralytics import YOLO
import easyocr

# Put your new medicine image here
image_path = "new_medicine.jpg"

# Load models
image_model = YOLO(
    "runs/classify/results/image_classification-2/weights/best.pt"
)

text_model = joblib.load("models/text_model.pkl")
vectorizer = joblib.load("models/tfidf_vectorizer.pkl")

reader = easyocr.Reader(["en"], gpu=False)

# Image prediction
result = image_model.predict(image_path, verbose=False)[0]
image_probs = result.probs.data.cpu().numpy()
names = result.names

fake_index = [i for i, name in names.items() if name == "Fake"][0]
real_index = [i for i, name in names.items() if name == "Real"][0]

image_fake = image_probs[fake_index]
image_real = image_probs[real_index]

# OCR
image = cv2.imread(image_path)
text = " ".join(reader.readtext(image, detail=0))

# Text prediction
X_text = vectorizer.transform([text])
text_probs = text_model.predict_proba(X_text)[0]

text_classes = list(text_model.classes_)
text_fake = text_probs[text_classes.index("Fake")]
text_real = text_probs[text_classes.index("Real")]

# 50% image + 50% text
final_fake = (image_fake + text_fake) / 2
final_real = (image_real + text_real) / 2

prediction = "Fake" if final_fake > final_real else "Real"
confidence = max(final_fake, final_real) * 100

print("\n===== COUNTERFEIT MEDICINE PREDICTION =====")
print("OCR Text:", text)
print("Image Fake Probability:", round(image_fake, 4))
print("Text Fake Probability:", round(text_fake, 4))
print("Final Prediction:", prediction)
print("Confidence:", round(confidence, 2), "%")