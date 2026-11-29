import cv2
import numpy as np
import glob
import os

SQUARE_SIZE_MM = 28.0  
IMAGE_FOLDER = "images/*.jpeg"

# Try these different grid sizes based on your image
BOARD_SIZES_TO_TRY = [(7, 7), (8, 8), (6, 8), (8, 6), (7, 9), (9, 7)]

os.makedirs("output", exist_ok=True)

images = glob.glob(IMAGE_FOLDER)
if not images:
    print(f"Error: No images found in {IMAGE_FOLDER}.")
    exit()

print(f"Found {len(images)} images. Processing...")

best_objpoints = []
best_imgpoints = []
best_size = None
gray_shape = None

for b_size in BOARD_SIZES_TO_TRY:
    print(f"\n--- Testing Board Size: {b_size} ---")
    objpoints = []
    imgpoints = []
    
    # Create object points
    objp = np.zeros((b_size[0] * b_size[1], 3), np.float32)
    objp[:, :2] = np.mgrid[0:b_size[0], 0:b_size[1]].T.reshape(-1, 2)
    objp *= SQUARE_SIZE_MM
    
    for fname in images:
        img = cv2.imread(fname)
        if img is None: continue
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        gray_shape = gray.shape[::-1]
        
        # Try standard method
        ret, corners = cv2.findChessboardCorners(gray, b_size, None)
        
        # If standard fails, try the SB method
        if not ret:
            ret, corners = cv2.findChessboardCornersSB(gray, b_size, None)
            
        if ret == True:
            objpoints.append(objp)
            if corners.shape[1] == 1: # SB method returns different shape
                corners2 = corners
            else:
                corners2 = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), 
                                            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001))
            imgpoints.append(corners2)
            
    print(f"Successfully found corners in {len(objpoints)} images.")
    
    # If this size found more images than before, keep it
    if len(objpoints) > len(best_objpoints):
        best_objpoints = objpoints
        best_imgpoints = imgpoints
        best_size = b_size

if len(best_objpoints) > 3: # Need at least a few images to calibrate
    print(f"\n--- CALIBRATING WITH BOARD SIZE {best_size} ---")
    ret, mtx, dist, rvecs, tvecs = cv2.calibrateCamera(best_objpoints, best_imgpoints, gray_shape, None, None)
    
    print(f"Reprojection Error: {ret:.4f} pixels")
    np.savez("output/calibration_params.npz", mtx=mtx, dist=dist)
    print("Saved to calibration/output/calibration_params.npz")
else:
    print("\nError: Could not find the checkerboard in enough images. Make sure the board is completely flat and fully visible in the photos.")