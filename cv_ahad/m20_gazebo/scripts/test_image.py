#!/usr/bin/env python3
from ultralytics import YOLO
import cv2

model = YOLO('yolov8n.pt')
image_path = '/home/abdul_ahad/zidane.jpg'

frame = cv2.imread(image_path)
results = model.track(frame, persist=True, tracker='bytetrack.yaml', verbose=False)
annotated = results[0].plot()

box_ids = results[0].boxes.id
if box_ids is not None:
    boxes = results[0].boxes.xyxy
    classes = results[0].boxes.cls
    confs = results[0].boxes.conf
    n = len(box_ids)
    for i in range(n):
        tid = int(box_ids[i])
        cls = int(classes[i])
        label = model.names[cls]
        conf = float(confs[i])
        print('ID:', tid, 'Label:', label, 'Confidence:', round(conf, 2))
else:
    print('No tracked objects found.')

cv2.imwrite('/home/abdul_ahad/test_image_output2.jpg', annotated)
print('Saved output to /home/abdul_ahad/test_image_output.jpg')
