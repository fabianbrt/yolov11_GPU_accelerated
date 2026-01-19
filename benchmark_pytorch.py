from ultralytics import YOLO
import cv2
import time
import numpy as np

MODEL_PATH = "yolo11n.pt"
IMG_SIZE = 640
N = 200    


model = YOLO(MODEL_PATH)


img = cv2.imread("test.jpg")
img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))


for _ in range(10):
    _ = model.predict(img, imgsz=IMG_SIZE, verbose=False)



start = time.time()
for _ in range(N):
    model.predict(img, imgsz=IMG_SIZE, verbose=False)
end = time.time()

fps = N / (end - start)




print(f"No of processed images: {N}")
print(f"Total Time: {end - start:.3f} sec")
print(f"FPS: {fps:.2f}")


