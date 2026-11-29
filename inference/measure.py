import cv2
import torch
import torch.nn as nn
import numpy as np
import argparse
import os

# Define the same architecture used in training
class SimpleSegNet(nn.Module):
    def __init__(self):
        super(SimpleSegNet, self).__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 1, 1)
        )
    def forward(self, x):
        return torch.sigmoid(self.net(x))

def main(image_path):
    print(f"Processing: {image_path}")
    
    # 1. Load Image
    img = cv2.imread(image_path)
    if img is None:
        print("Error: Could not load image.")
        return

    # 2. Load Model
    model = SimpleSegNet()
    model.load_state_dict(torch.load(r"C:\Users\saboor\measure-it\models\weights\unet.pth", map_location=torch.device('cpu')))
    model.eval()

    # 3. Segment the Book
    orig_h, orig_w = img.shape[:2]
    img_resized = cv2.resize(img, (256, 256))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img_tensor = torch.tensor(np.transpose(img_rgb, (2, 0, 1))).unsqueeze(0)

    with torch.no_grad():
        output = model(img_tensor)
    
    mask = output.squeeze().numpy()
    mask = cv2.resize(mask, (orig_w, orig_h))
    mask_binary = (mask > 0.5).astype(np.uint8) * 255

    # 4. Find Contours
    contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("Object not found.")
        return
    
    largest_contour = max(contours, key=cv2.contourArea)
    
    # 5. Measure Book Bounding Box
    x, y, w, h = cv2.boundingRect(largest_contour)

    # 6. Find Reference Object (Credit Card) using contour detection
    # We look for a rectangular shape that is not the book
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    card_contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    
    card_w_px = 0
    for cnt in card_contours:
        approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
        # Credit cards are rectangles with 4 corners
        if len(approx) == 4:
            xc, yc, wc, hc = cv2.boundingRect(approx)
            # Ensure it's not the book and has a reasonable size
            if abs(xc - x) > 50 and wc > 30 and wc < 300:
                card_w_px = wc
                cv2.rectangle(img, (xc, yc), (xc + wc, yc + hc), (0, 255, 0), 2)
                cv2.putText(img, "Reference", (xc, yc - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2)
                break

    if card_w_px == 0:
        print("Reference not found. Cannot calculate mm.")
        return

    # 7. Calculate Pixels to MM
    CARD_WIDTH_MM = 85.6
    mm_per_pixel = CARD_WIDTH_MM / card_w_px

    # 8. Calculate Book Dimensions in MM
    book_width_mm = w * mm_per_pixel
    book_height_mm = h * mm_per_pixel

    # 9. Draw Book Bounding Box and Output
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.putText(img, f"Book: {book_width_mm:.1f}mm x {book_height_mm:.1f}mm", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    print(f"\n--- RESULTS ---")
    print(f"Width: {book_width_mm:.1f} mm")
    print(f"Height: {book_height_mm:.1f} mm")
    print(f"Confidence (mm/px): {mm_per_pixel:.4f}")

    out_path = "output_result.jpg"
    cv2.imwrite(out_path, img)
    print(f"Saved overlay to {out_path}")

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        main(sys.argv[1])
    else:
        # If no image is provided, test on the first image in the dataset
        test_img = r"C:\Users\saboor\measure-it\dataset\images\img_000.jpg"
        main(test_img)