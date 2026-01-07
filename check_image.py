from PIL import Image
import numpy as np

# Load image
img_path = "data/messi1.jpg"
img = Image.open(img_path).convert("RGB")

# Resize to 128x128 (for example)
img = img.resize((128, 128))

# Convert to array
arr = np.array(img) / 255.0

print("Image shape:", arr.shape)
print("Min pixel value:", arr.min())
print("Max pixel value:", arr.max())
