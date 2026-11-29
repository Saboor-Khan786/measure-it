import cv2
import numpy as np
import glob
import os

img_dir = "images"
label_dir = "labels"
os.makedirs(label_dir, exist_ok=True)

images = glob.glob(f"{img_dir}/*.jpg")
print(f"Found {len(images)} images for labeling...")

for img_path in images:
    img = cv2.imread(img_path)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    
    # Simple thresholding to find the book (assuming it's darker than the table)
    # We blur it first to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blurred, 100, 255, cv2.THRESH_BINARY_INV)
    
    # Save the mask
    filename = os.path.basename(img_path).replace(".jpg", ".png")
    cv2.imwrite(f"{label_dir}/{filename}", thresh)

print("Auto-labeling complete! Check the dataset/labels folder.")