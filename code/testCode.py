import numpy as np
import cv2
from PIL import Image
print(Image.open("gt_masks/00000.png").size)
print(Image.open("predictions/00000.png").size)
print(np.unique(cv2.imread("gt_masks/00000.png", 0)))
print(np.unique(cv2.imread("predictions/00000.png", 0)))

gt = np.array(Image.open("gt_masks/00000.png"))
pred = np.array(Image.open("predictions/00000.png"))

print("GT shape:", gt.shape, "Pred shape:", pred.shape)
print("GT unique:", np.unique(gt))
print("Pred unique:", np.unique(pred))
print("Same size:", gt.shape == pred.shape)