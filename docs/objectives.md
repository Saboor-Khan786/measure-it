Objectives

The following measurable objectives (MO) define the success criteria for this measurement system.
MO-1: Measurement Accuracy
What is measured:The mean absolute error (MAE) in millimeters for the width of the book.
How: A script compares the system's automated output (width in mm) against a hand-measured ground truth file using a ruler. 
Target: < 5.0 mm MAE over 10 held-out test images.
Conditions: Indoor lighting, camera parallel to the table, book and credit card on the same flat plane.
Not included:Images where the credit card is obscured or where the book is partially out of frame.

MO-2: Segmentation Quality
What is measured:Intersection over Union (IoU) of the generated segmentation mask compared to the ground truth mask.
How:Evaluated on the held-out test split using a Python evaluation script.
Target:> 0.75 IoU.
Conditions:Test images generated from the augmented dataset.
Not included:Blurry images.

MO-3: Inference Speed
What is measured:End-to-end processing time (from image load to mm output).
How:Time 5 consecutive runs and report the median time.
Target:< 2.5 seconds per image on CPU.
Conditions:Standard laptop CPU, no GPU acceleration.
Not included:Model training time.