Definition of Done

The work is considered complete when the following criteria are met. Evidence is linked beside each item.

Calibration:20+ checkerboard images processed with OpenCV. Reprojection error reported. 
Evidence:Saved to `calibration/output/calibration_params.npz`.
Dataset Split:70+ images undistorted and split into train/val/test (70/20/10). 
Evidence:dataset/images/` and `dataset/split.txt`.
Model Selection:Trained a segmentation model that is not YOLO or Roboflow. 
Evidence:U-Net architecture implemented in `models/train.py`.
Pipeline:One command runs image to mm, handling exceptions (object/reference not found). 
Evidence:inference/measure.py`.
Accuracy:Table of 10 instances with MAE and percentage error reported. 
Evidence:measurement/results.md`.
Undistortion Proof:Comparison of raw vs undistorted measurement errors. 
Evidence:`measurement/results.md`.
Loom Recording:< 5 minutes, answering K1-K4 without notes.
Submission:Pull Request created and links replied to the assessor.