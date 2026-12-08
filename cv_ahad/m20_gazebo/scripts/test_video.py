#!/usr/bin/env python3
from ultralytics import YOLO
import cv2

model = YOLO('yolov8n.pt')
video_path = '/home/abdul_ahad/test_video.mp4'
output_path = '/home/abdul_ahad/test_video_output.mp4'

cap = cv2.VideoCapture(video_path)
fps = cap.get(cv2.CAP_PROP_FPS)
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

fourcc = cv2.VideoWriter_fourcc(*'mp4v')
writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

frame_num = 0
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break
    frame_num += 1

    results = model.track(frame, persist=True, tracker='bytetrack.yaml', verbose=False)
    annotated = results[0].plot()
    writer.write(annotated)

    box_ids = results[0].boxes.id
    if box_ids is not None:
        classes = results[0].boxes.cls
        n = len(box_ids)
        labels = []
        for i in range(n):
            tid = int(box_ids[i])
            cls = int(classes[i])
            label = model.names[cls]
            labels.append('ID' + str(tid) + ':' + label)
        print('Frame', frame_num, '-', ', '.join(labels))
    else:
        print('Frame', frame_num, '- no objects')

cap.release()
writer.release()
print('Saved output to', output_path)
