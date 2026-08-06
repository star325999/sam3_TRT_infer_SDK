import cv2
from sam3_sdk import SAM3

model = SAM3()
image = cv2.imread(r"D:\path\to\image.jpg")
mask = model.predict(image, "gold wire")
cv2.imwrite("mask.png", mask)
