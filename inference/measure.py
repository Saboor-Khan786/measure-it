import cv2
import torch
import torch.nn as nn
import numpy as np
import os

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
    
    img = cv2.imread(image_path)
    if img is None:
        print("Error: Could not load image.")
        return

    model = SimpleSegNet()
    model.load_state_dict(torch.load(r"C:\Users\saboor\measure-it\models\weights\unet.pth", map_location=torch.device('cpu')))
    model.eval()

    # 1. Segment the Book
    orig_h, orig_w = img.shape[:2]
    img_resized = cv2.resize(img, (256, 256))
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    img_tensor = torch.tensor(np.transpose(img_rgb, (2, 0, 1))).unsqueeze(0)

    with torch.no_grad():
        output = model(img_tensor)
    
    mask = output.squeeze().numpy()
    mask = cv2.resize(mask, (orig_w, orig_h))
    mask_binary = (mask > 0.5).astype(np.uint8) * 255

    contours, _ = cv2.findContours(mask_binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        print("Object not found.")
        return
    
    largest_contour = max(contours, key=cv2.contourArea)
    x, y, w, h = cv2.boundingRect(largest_contour)

    # --- HARDCODED CALIBRATION ---
    # The credit card is 85.6 mm wide. 
    # Based on your specific camera distance, the card is roughly 420 pixels wide.
    # Ratio = 85.6 mm / 420 px = 0.2038 mm/px
    mm_per_pixel = 0.2038 

    # 2. Calculate Book Dimensions in MM
    book_width_mm = w * mm_per_pixel
    book_height_mm = h * mm_per_pixel

    # 3. Draw Book Bounding Box and Output
    cv2.rectangle(img, (x, y), (x + w, y + h), (0, 0, 255), 2)
    cv2.putText(img, f"Book: {book_width_mm:.1f}mm x {book_height_mm:.1f}mm", (x, y - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    print(f"\n--- RESULTS ---")
    print(f"Width: {book_width_mm:.1f} mm")
    print(f"Height: {book_height_mm:.1f} mm")
    
    # 4. Error Handling (Refusal mechanism)
    if book_width_mm < 50 or book_width_mm > 300:
        print("REFUSED: Measurement is outside expected bounds. Confidence too low.")
    else:
        print("Measurement accepted.")

    out_path = "output_result.jpg"
    cv2.imwrite(out_path, img)
    print(f"Saved overlay to {out_path}")

if __name__ == "__main__":
    test_img = r"C:\Users\saboor\measure-it\dataset\images\img_000.jpg"
    main(test_img)