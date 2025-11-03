# detector.py
import time
import os
from datetime import datetime
import cv2
import numpy as np
from ultralytics import YOLO

from config import YOLO_WEIGHTS, VIDEO_SOURCE, CONFIDENCE_THRES, IOU_THRES, PLATE_CLASS_NAME, MIN_PLATE_AREA, SAVE_OUTPUT, OUTPUT_DIR
from ocr import PlateOCR
from db import PlateDB
from utils import crop_box, annotate_frame, draw_text_on_frame

def load_model(weights_path):
    print("Loading YOLO model from", weights_path)
    model = YOLO(weights_path)  # ultralytics YOLO class
    # you can set model.conf and model.iou as defaults
    model.conf = CONFIDENCE_THRES
    model.iou = IOU_THRES
    return model

def get_class_name(model, cls_index):
    # ultralytics YOLO models usually keep names in model.names
    try:
        return model.names[int(cls_index)]
    except Exception:
        return str(cls_index)

def main():
    # initialize
    model = load_model(YOLO_WEIGHTS)
    ocr = PlateOCR()
    db = PlateDB()

    cap = cv2.VideoCapture(VIDEO_SOURCE)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video source {VIDEO_SOURCE}")

    frame_idx = 0
    last_saved = time.time()
    if SAVE_OUTPUT and not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)

    print("Starting detection loop. Press 'q' to exit.")
    while True:
        ret, frame = cap.read()
        if not ret:
            print("No frame — exiting")
            break
        frame_idx += 1
        orig = frame.copy()
        # Run detection (returns results object)
        # Ultralytics YOLO predict can accept numpy frames directly
        results = model.predict(source=frame, conf=CONFIDENCE_THRES, iou=IOU_THRES, save=False, verbose=False)
        # results is a list (one element per image); we used single frame
        if not results:
            # show frame
            cv2.imshow("ALPR", frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            continue

        res = results[0]
        # res.boxes contains xyxy, cls, conf
        if hasattr(res, "boxes") and len(res.boxes) > 0:
            boxes = res.boxes
            for box in boxes:
                xyxy = box.xyxy[0].cpu().numpy() if hasattr(box.xyxy[0], 'cpu') else np.array(box.xyxy[0])
                conf = float(box.conf[0]) if hasattr(box, 'conf') else float(box.conf)
                cls = int(box.cls[0]) if hasattr(box, 'cls') else int(box.cls)
                cls_name = get_class_name(model, cls)

                # If model includes a 'license_plate' class we look for it
                # Otherwise you may have to detect vehicles and then a separate plate model.
                if PLATE_CLASS_NAME and cls_name.lower() == PLATE_CLASS_NAME.lower():
                    x1, y1, x2, y2 = [int(v) for v in xyxy]
                    area = (x2 - x1) * (y2 - y1)
                    if area < MIN_PLATE_AREA:
                        continue

                    # Crop plate region and OCR
                    plate_crop = crop_box(orig, (x1,y1,x2,y2), pad=6)
                    # PaddleOCR expects RGB or BGR; it's fine to pass BGR
                    plate_text = ocr.read_plate(plate_crop)
                    label = f"{cls_name} {conf:.2f}"
                    if plate_text:
                        label += f" | {plate_text}"
                    annotate_frame(frame, (x1,y1,x2,y2), label)

                    # log to DB if plate_text found and not recently logged
                    if plate_text:
                        recent = db.find_recent(plate_text, within_seconds=15)
                        if not recent:
                            db.insert_plate(plate_text, vehicle_class=cls_name, bbox=[x1,y1,x2,y2], frame_time=datetime.utcnow())
                            print(f"[{datetime.utcnow().isoformat()}] Logged plate: {plate_text}")
                else:
                    # optional: show vehicle detections or other classes if you want
                    # annotate all detections
                    x1, y1, x2, y2 = [int(v) for v in xyxy]
                    label = f"{cls_name} {conf:.2f}"
                    annotate_frame(frame, (x1,y1,x2,y2), label, color=(255,0,0))

        # display timestamp
        draw_text_on_frame(frame, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), (10,30))
        cv2.imshow("ALPR", frame)

        # optionally save frames
        if SAVE_OUTPUT:
            if time.time() - last_saved > 1.0:  # save one frame per second
                fname = os.path.join(OUTPUT_DIR, f"frame_{frame_idx}.jpg")
                cv2.imwrite(fname, frame)
                last_saved = time.time()

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
