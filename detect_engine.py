## detect_engine.py
#import time
#import cv2
#import numpy as np
#from ultralytics import YOLO
#from datetime import datetime
#
#from config import YOLO_WEIGHTS, CONFIDENCE_THRES, IOU_THRES, PLATE_CLASS_NAME, MIN_PLATE_AREA
#from ocr import PlateOCR
#from db import PlateDB
#from utils import crop_box, annotate_frame
#
#class Detector:
#    """
#    Single detector object that can process a video source (camera index or filepath).
#    It yields annotated frames and a list of recognized plates per frame.
#    """
#    def __init__(self, weights_path=YOLO_WEIGHTS):
#        print("Loading YOLO model from", weights_path)
#        self.model = YOLO(weights_path)
#        self.model.conf = CONFIDENCE_THRES
#        self.model.iou = IOU_THRES
#
#        self.ocr = PlateOCR()
#        try:
#            self.db = PlateDB()
#            print("Connected to MongoDB.")
#        except Exception as e:
#            print("Warning: Could not connect to MongoDB:", e)
#            self.db = None
#
#    def process_stream(self, source, frame_callback=None, stop_event=None, fps_limit=None):
#        """
#        source: 0 or 'path/to/video.mp4'
#        frame_callback: function(frame_bgr, recognized_list) -> None, called on each processed frame
#        stop_event: threading.Event to signal stop
#        fps_limit: maximum fps (optional)
#        """
#        cap = cv2.VideoCapture(source)
#        if not cap.isOpened():
#            raise RuntimeError(f"Cannot open video source {source}")
#
#        # reduce buffer for webcam responsiveness
#        try:
#            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
#        except Exception:
#            pass
#
#        last_time = 0
#        while True:
#            if stop_event is not None and stop_event.is_set():
#                break
#
#            ret, frame = cap.read()
#            if not ret:
#                # if video file ended, break
#                break
#
#            # FPS throttling if requested
#            if fps_limit:
#                cur = time.time()
#                if (cur - last_time) < (1.0 / fps_limit):
#                    time.sleep(max(0, (1.0 / fps_limit) - (cur - last_time)))
#                last_time = time.time()
#
#            orig = frame.copy()
#            recognized = []  # list of dicts {plate, cls_name, conf, bbox}
#
#            try:
#                results = self.model.predict(source=frame, conf=CONFIDENCE_THRES, iou=IOU_THRES, verbose=False)
#            except Exception as e:
#                # If model predict throws, continue
#                print("YOLO predict error:", e)
#                results = []
#
#            if results and len(results) > 0:
#                res = results[0]
#                if hasattr(res, "boxes") and len(res.boxes) > 0:
#                    for box in res.boxes:
#                        # compatibility across ultralytics versions
#                        try:
#                            xyxy = box.xyxy[0].cpu().numpy() if hasattr(box.xyxy[0], 'cpu') else np.array(box.xyxy[0])
#                        except Exception:
#                            xyxy = np.array(box.xyxy)
#                        try:
#                            conf = float(box.conf[0]) if hasattr(box, 'conf') else float(box.conf)
#                        except Exception:
#                            conf = 0.0
#                        try:
#                            cls = int(box.cls[0]) if hasattr(box, 'cls') else int(box.cls)
#                        except Exception:
#                            cls = int(box.cls)
#
#                        cls_name = self.get_class_name(cls)
#
#                        x1, y1, x2, y2 = [int(v) for v in xyxy]
#                        area = max(0, (x2 - x1) * (y2 - y1))
#                        if area < MIN_PLATE_AREA:
#                            # still annotate vehicle detections (optional)
#                            annotate_frame(frame, (x1,y1,x2,y2), f"{cls_name} {conf:.2f}", color=(255,0,0))
#                            continue
#
#                        # If this detection is a plate class, OCR it
#                        if PLATE_CLASS_NAME and cls_name.lower() == PLATE_CLASS_NAME.lower():
#                            plate_crop = crop_box(orig, (x1,y1,x2,y2), pad=6)
#                            plate_text = self.ocr.read_plate(plate_crop)
#                            label = f"{cls_name} {conf:.2f}"
#                            if plate_text:
#                                label += f" | {plate_text}"
#                            annotate_frame(frame, (x1,y1,x2,y2), label, color=(0,200,0))
#                            if plate_text:
#                                recognized.append({
#                                    "plate": plate_text,
#                                    "vehicle_class": cls_name,
#                                    "conf": conf,
#                                    "bbox": [x1,y1,x2,y2]
#                                })
#                                # insert to DB if connected and not recent
#                                if self.db:
#                                    recent = self.db.find_recent(plate_text, within_seconds=15)
#                                    if not recent:
#                                        try:
#                                            self.db.insert_plate(plate_text, vehicle_class=cls_name, bbox=[x1,y1,x2,y2], frame_time=datetime.utcnow())
#                                            print(f"[{datetime.utcnow().isoformat()}] Logged plate: {plate_text}")
#                                        except Exception as e:
#                                            print("DB insert failed:", e)
#                        else:
#                            # not a plate class - annotate as vehicle/class
#                            annotate_frame(frame, (x1,y1,x2,y2), f"{cls_name} {conf:.2f}", color=(255,0,0))
#            # call callback with frame and recognized list
#            if frame_callback:
#                try:
#                    frame_callback(frame, recognized)
#                except Exception as e:
#                    print("frame_callback error:", e)
#            # allow cooperative multitasking if stop_event not set
#        cap.release()
#
#    def get_class_name(self, cls_index):
#        try:
#            return self.model.names[int(cls_index)]
#        except Exception:
#            return str(cls_index)
#

# detect_engine.py
import time
import cv2
import numpy as np
from ultralytics import YOLO
from datetime import datetime

from config import YOLO_WEIGHTS, CONFIDENCE_THRES, IOU_THRES, PLATE_CLASS_NAME, MIN_PLATE_AREA
from ocr import PlateOCR
from db import PlateDB
from utils import crop_box, annotate_frame

class Detector:
    """
    Detects vehicles and license plates in live or recorded video.
    Each detected plate is OCR-read and annotated in real time.
    """
    def __init__(self, weights_path=YOLO_WEIGHTS):
        print("🚀 Loading YOLO model from", weights_path)
        self.model = YOLO(weights_path)
        self.model.conf = CONFIDENCE_THRES
        self.model.iou = IOU_THRES

        self.ocr = PlateOCR()
        try:
            self.db = PlateDB()
            print("✅ Connected to MongoDB.")
        except Exception as e:
            print("⚠️ Warning: Could not connect to MongoDB:", e)
            self.db = None

    def process_stream(self, source, frame_callback=None, stop_event=None, fps_limit=None):
        """
        Process a live or video stream, detecting multiple number plates per frame.
        """
        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            raise RuntimeError(f"Cannot open video source {source}")

        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        except Exception:
            pass

        last_time = 0
        while True:
            if stop_event is not None and stop_event.is_set():
                break

            ret, frame = cap.read()
            if not ret:
                break  # video ended or camera disconnected

            if fps_limit:
                cur = time.time()
                if (cur - last_time) < (1.0 / fps_limit):
                    time.sleep(max(0, (1.0 / fps_limit) - (cur - last_time)))
                last_time = time.time()

            orig = frame.copy()
            recognized = []

            try:
                results = self.model.predict(source=frame, conf=CONFIDENCE_THRES, iou=IOU_THRES, verbose=False)
            except Exception as e:
                print("YOLO predict error:", e)
                results = []

            if results and len(results) > 0:
                res = results[0]
                if hasattr(res, "boxes") and len(res.boxes) > 0:
                    for box in res.boxes:
                        try:
                            xyxy = box.xyxy[0].cpu().numpy()
                        except Exception:
                            xyxy = np.array(box.xyxy)
                        conf = float(box.conf[0]) if hasattr(box, 'conf') else 0.0
                        cls = int(box.cls[0]) if hasattr(box, 'cls') else 0
                        cls_name = self.get_class_name(cls)

                        x1, y1, x2, y2 = [int(v) for v in xyxy]
                        area = max(0, (x2 - x1) * (y2 - y1))

                        if area < MIN_PLATE_AREA:
                            annotate_frame(frame, (x1,y1,x2,y2), f"{cls_name} ({conf:.2f})", color=(255,0,0))
                            continue

                        # Handle plate detection + OCR
                        if PLATE_CLASS_NAME and cls_name.lower() == PLATE_CLASS_NAME.lower():
                            plate_crop = crop_box(orig, (x1,y1,x2,y2), pad=6)
                            plate_text = self.ocr.read_plate(plate_crop)
                            label = f"{cls_name} ({conf:.2f})"
                            #if plate_text:
                            #    label = f"{plate_text}"  # show plate number as main label
                            if plate_text:
                                label = f"{cls_name} | {plate_text}"  # show both vehicle and number

                            annotate_frame(frame, (x1,y1,x2,y2), label, color=(0,200,0))

                            if plate_text:
                                recognized.append({
                                    "plate": plate_text,
                                    "vehicle_class": cls_name,
                                    "conf": conf,
                                    "bbox": [x1,y1,x2,y2]
                                })

                                if self.db:
                                    recent = self.db.find_recent(plate_text, within_seconds=15)
                                    if not recent:
                                        try:
                                            self.db.insert_plate(
                                                plate_text, vehicle_class=cls_name,
                                                bbox=[x1,y1,x2,y2],
                                                frame_time=datetime.utcnow()
                                            )
                                            print(f"🆕 Logged plate: {plate_text}")
                                        except Exception as e:
                                            print("DB insert failed:", e)
                        else:
                            # Non-plate (e.g., vehicle)
                            annotate_frame(frame, (x1,y1,x2,y2), f"{cls_name} ({conf:.2f})", color=(255,0,0))

            if frame_callback:
                try:
                    frame_callback(frame, recognized)
                except Exception as e:
                    print("frame_callback error:", e)

        cap.release()

    def get_class_name(self, cls_index):
        try:
            return self.model.names[int(cls_index)]
        except Exception:
            return str(cls_index)
