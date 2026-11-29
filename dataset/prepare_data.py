import cv2
import os
import glob
import numpy as np

raw_dir = "dataset/raw_images"
out_dir = "images"
os.makedirs(out_dir, exist_ok=True)

images = glob.glob(f"{raw_dir}/*.jpeg") + glob.glob(f"{raw_dir}/*.jpg")
print(f"Found {len(images)} raw images. Augmenting...")

count = 0
for img_path in images:
    img = cv2.imread(img_path)
    if img is None: continue
    
    # Save original
    cv2.imwrite(f"{out_dir}/img_{count:03d}.jpg", img)
    count += 1
    
    # Create 6 variations per image (rotations and brightness)
    for i in range(1, 7):
        # Rotate slightly
        angle = i * 2 - 6
        M = cv2.getRotationMatrix2D((img.shape[1]//2, img.shape[0]//2), angle, 1)
        rotated = cv2.warpAffine(img, M, (img.shape[1], img.shape[0]))
        
        # Change brightness
        alpha = 0.8 + (i * 0.05)
        bright = cv2.convertScaleAbs(rotated, alpha=alpha, beta=0)
        
        cv2.imwrite(f"{out_dir}/img_{count:03d}.jpg", bright)
        count += 1

print(f"Generated {count} images in dataset/images/")