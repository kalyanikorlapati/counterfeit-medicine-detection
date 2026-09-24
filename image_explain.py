import os
import cv2
import torch
import numpy as np
from PIL import Image
from ultralytics import YOLO
from pytorch_grad_cam import GradCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import show_cam_on_image


# Load YOLO classification model
yolo = YOLO(
    "runs/classify/results/image_classification-2/weights/best.pt"
)

model = yolo.model
model.eval()

# Enable gradients
for param in model.parameters():
    param.requires_grad = True


# Wrapper for YOLO model
class YOLOWrapper(torch.nn.Module):

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        output = self.model(x)

        if isinstance(output, tuple):
            output = output[0]

        return output


wrapped_model = YOLOWrapper(model)
wrapped_model.eval()


# Select test image
folder = "dataset/dataset/test/Fake"

image_file = next(
    f for f in os.listdir(folder)
    if f.lower().endswith((".jpg", ".jpeg", ".png"))
)

image_path = os.path.join(folder, image_file)

print("Image:", image_path)


# Load image
original = Image.open(image_path).convert("RGB")
original = np.array(original)

image = cv2.resize(original, (224, 224))

rgb_image = image.astype(np.float32) / 255.0


# Convert image to tensor
input_tensor = torch.from_numpy(
    rgb_image.transpose(2, 0, 1)
).unsqueeze(0).float()

input_tensor.requires_grad = True


# Get prediction
output = wrapped_model(input_tensor)

prediction = torch.argmax(output, dim=1).item()

print("Predicted class index:", prediction)


# Target convolutional layer
target_layer = model.model[-2]


# Create Grad-CAM
cam = GradCAM(
    model=wrapped_model,
    target_layers=[target_layer]
)

targets = [
    ClassifierOutputTarget(prediction)
]


# Generate Grad-CAM
grayscale_cam = cam(
    input_tensor=input_tensor,
    targets=targets
)[0]


# Create heatmap
visualization = show_cam_on_image(
    rgb_image,
    grayscale_cam,
    use_rgb=True
)


# Save result
output_path = "results/gradcam_result.jpg"

cv2.imwrite(
    output_path,
    cv2.cvtColor(
        visualization,
        cv2.COLOR_RGB2BGR
    )
)

print("Grad-CAM saved to:", output_path)