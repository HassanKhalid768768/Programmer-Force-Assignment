Facial Feature Detector – Unified Demo
This script performs gender classification, glasses detection, and shirt color classification on a single image using pretrained models.

File Location
demo_one.py
Path:
C:\Users\hassa\OneDrive\Desktop\facial-feature-detector\notebooks\demo_one.py

Project Structure
facial-feature-detector/
├── notebooks/
│ └── demo_all.py
│ └── demo_one.py
├── models/
│ ├── gender_classifier.pth
│ ├── glasses_classifier.pth
│ └── shirt_color_classifier.pth
├── test_images/
│ └── 000001.jpg
└── README.txt

Requirements
Python version: 3.7 or higher

Install dependencies:

pip install torch torchvision pillow

How to Run
Make sure the image you want to test (e.g., 000001.jpg) is in the test_images folder.

Open demo_one.py and set this variable to the correct image path:

image_path = r"C:\Users\hassa\OneDrive\Desktop\facial-feature-detector\test_images\000001.jpg"

Open command prompt and run the script:

python C:\Users\hassa\OneDrive\Desktop\facial-feature-detector\notebooks\demo_one.py

Expected Output
✅ Prediction for '000001.jpg':
➤ Gender : Male
➤ Glasses : No Glasses
➤ Shirt Color : Blue

Notes
All models are based on ResNet18.

The script auto-corrects the glasses prediction (inverted logic).

The .pth model files must be in the models/ folder.

The image must be in RGB format (standard .jpg is fine).

Troubleshooting
If you get a "file not found" error, verify the image path.

If predictions don't show, check model files are in place and named correctly.

If torch or torchvision errors appear, reinstall them using pip.