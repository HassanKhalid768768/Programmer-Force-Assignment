import os
import torch
from torchvision import models, transforms
from PIL import Image
import torch.nn as nn

# ✅ Paths
image_dir = r"C:\Users\hassa\OneDrive\Desktop\facial-feature-detector\test_images"
model_path = r"C:\Users\hassa\OneDrive\Desktop\facial-feature-detector\models\shirt_color_classifier.pth"
class_names = ['black', 'blue', 'green', 'red', 'white']

# ✅ Image transform
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# ✅ Load model
model = models.resnet18(pretrained=False)
model.fc = nn.Linear(model.fc.in_features, 5)
model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
model.eval()

# ✅ Run inference on 000001.jpg to 000100.jpg
for i in range(1, 101):
    image_name = f"{i:06}.jpg"  # <- Fix: format as 6-digit filename
    image_path = os.path.join(image_dir, image_name)

    if not os.path.exists(image_path):
        print(f"Image not found: {image_name}")
        continue

    try:
        image = Image.open(image_path).convert("RGB")
        image = transform(image).unsqueeze(0)

        with torch.no_grad():
            outputs = model(image)
            predicted = torch.argmax(outputs, 1).item()
            label = class_names[predicted]
            print(f"{image_name}: {label}")

    except Exception as e:
        print(f"Error processing {image_name}: {e}")
