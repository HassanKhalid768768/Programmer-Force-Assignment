import os
import torch
from torchvision import models, transforms
from PIL import Image
import torch.nn as nn

# === Paths ===
test_dir = r"C:\Users\hassa\OneDrive\Desktop\facial-feature-detector\test_images"
gender_model_path = r"C:\Users\hassa\OneDrive\Desktop\facial-feature-detector\models\gender_classifier.pth"
glasses_model_path = r"C:\Users\hassa\OneDrive\Desktop\facial-feature-detector\models\glasses_classifier.pth"
shirt_model_path = r"C:\Users\hassa\OneDrive\Desktop\facial-feature-detector\models\shirt_color_classifier.pth"

# === Class Labels ===
gender_labels = ['Male', 'Female']
glasses_labels = ['Glasses', 'No Glasses']
shirt_labels = ['black', 'blue', 'green', 'red', 'white']

# === Image Transform ===
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
])

# === Helper to Load Model ===
def load_model(num_classes, model_path):
    model = models.resnet18(pretrained=False)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model.load_state_dict(torch.load(model_path, map_location=torch.device('cpu')))
    model.eval()
    return model

# === Load Models ===
gender_model = load_model(2, gender_model_path)
glasses_model = load_model(2, glasses_model_path)
shirt_model = load_model(5, shirt_model_path)

# === Process All Images from 000001 to 000100 ===
for i in range(1, 101):
    filename = f"{i:06d}.jpg"  # '000001.jpg' to '000100.jpg'
    image_path = os.path.join(test_dir, filename)

    if not os.path.exists(image_path):
        print(f"❌ Image not found: {filename}")
        continue

    try:
        image = Image.open(image_path).convert("RGB")
        image_tensor = transform(image).unsqueeze(0)

        with torch.no_grad():
            gender_pred = gender_labels[torch.argmax(gender_model(image_tensor), 1).item()]
            glasses_pred = glasses_labels[torch.argmax(glasses_model(image_tensor), 1).item()]
            shirt_pred = shirt_labels[torch.argmax(shirt_model(image_tensor), 1).item()]

        print(f"\n✅ Prediction for '{filename}':")
        print(f"   ➤ Gender       : {gender_pred}")
        print(f"   ➤ Glasses      : {glasses_pred}")
        print(f"   ➤ Shirt Color  : {shirt_pred}")

    except Exception as e:
        print(f"❌ Error processing {filename}: {e}")
