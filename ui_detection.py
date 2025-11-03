# ui_detection.py
"""
Tkinter GUI for ANPR (YOLOv8 + EasyOCR) - Live camera or video file detection.
Place this file in the same folder as config.py, db.py, utils.py and best.pt.

Usage:
    python ui_detection.py

Requirements (some may already be installed):
    pip install ultralytics opencv-python pillow easyocr pymongo
"""

import threading
import queue
import time
import os
from datetime import datetime

import cv2
from PIL import Image, ImageTk
import tkinter as tk
from tkinter import ttk, filedialog, messagebox

from ultralytics import YOLO
import numpy as np
import easyocr

# Import your existing modules
from config import YOLO_WEIGHTS, CONFIDENCE_THRES, IOU_THRES, PLATE_CLASS_NAME, MIN_PLATE_AREA, MONGO_DB, MONGO_COLLECTION, MONGO_URI
from db import PlateDB
from utils import crop_box, annotate_frame

# ---- Detector class (embedded) ----
class SimpleDetector:
    def __init__(self, weights_path=YOLO_WEIGHTS, ocr_langs=('en',)):
        print("Loading YOLO model from", weights_path)
        self.model = YOLO(weights_path)
        # set defaults
        self.model.conf = CONFIDENCE_THRES
        self.model.iou = IOU_THRES

        # EasyOCR reader
        print("Loading EasyOCR reader...")
        self.ocr_reader = easyocr.Reader(list(ocr_langs), gpu=False)  # set gpu=True if you installed GPU support
        # DB
        try:
            self.db = PlateDB()
            print("Connected to MongoDB.")
        except Exception as e:
            print("Warning: couldn't connect to MongoDB:", e)
            self.db = None

    def _get_class_name(self, cls_index):
        try:
            return self.model.names[int(cls_index)]
        except Exception:
            return str(cls_index)

    def process_frame(self, frame_bgr):
        """
        Process a single BGR frame.
        Returns: annotated_frame (BGR), recognized list of dicts
        """
        orig = frame_bgr.copy()
        recognized = []

        # Ultralytics predict -> use model.predict on numpy arrays
        try:
            results = self.model.predict(source=frame_bgr, conf=CONFIDENCE_THRES, iou=IOU_THRES, verbose=False)
        except Exception as e:
            print("YOLO predict error:", e)
            return frame_bgr, recognized

        if not results:
            return frame_bgr, recognized

        res = results[0]
        if not hasattr(res, "boxes") or len(res.boxes) == 0:
            return frame_bgr, recognized

        for box in res.boxes:
            # extract values safely across ultralytics versions
            try:
                xyxy = box.xyxy[0].cpu().numpy()
            except Exception:
                try:
                    xyxy = np.array(box.xyxy)
                except Exception:
                    continue
            try:
                conf = float(box.conf[0]) if hasattr(box, 'conf') else float(box.conf)
            except Exception:
                conf = 0.0
            try:
                cls = int(box.cls[0]) if hasattr(box, 'cls') else int(box.cls)
            except Exception:
                cls = int(box.cls)

            cls_name = self._get_class_name(cls)
            x1, y1, x2, y2 = [int(v) for v in xyxy]
            area = max(0, (x2 - x1) * (y2 - y1))

            # Skip tiny boxes
            if area < MIN_PLATE_AREA:
                annotate_frame(frame_bgr, (x1, y1, x2, y2), f"{cls_name} ({conf:.2f})", color=(255,0,0))
                continue

            # If it's the plate class (match name)
            if PLATE_CLASS_NAME and cls_name.lower() == PLATE_CLASS_NAME.lower():
                # expand crop a bit (helps OCR)
                plate_crop = crop_box(orig, (x1, y1, x2, y2), pad=12)
                if plate_crop.size == 0 or plate_crop.shape[0] == 0 or plate_crop.shape[1] == 0:
                    annotate_frame(frame_bgr, (x1, y1, x2, y2), f"{cls_name} ({conf:.2f})", color=(0,200,0))
                    continue

                # EasyOCR needs RGB (it accepts BGR sometimes, but convert to be safe)
                plate_crop_rgb = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2RGB)

                # run OCR
                try:
                    ocr_results = self.ocr_reader.readtext(plate_crop_rgb)
                except Exception as e:
                    print("EasyOCR error:", e)
                    ocr_results = []

                # pick best result by confidence
                best_text = ""
                best_conf = 0.0
                for (bbox, text, prob) in ocr_results:
                    # simple cleanup: uppercase and remove stray chars
                    t = text.strip().upper()
                    if prob > best_conf and len(t) > 0:
                        best_conf = prob
                        best_text = t

                # debug print
                # print("OCR:", best_text, best_conf)

                if best_text and len(best_text) > 0:
                    # Format label: you asked to show number prominently
                    label = f"{best_text}"
                    annotate_frame(frame_bgr, (x1, y1, x2, y2), label, color=(0,200,0))

                    recognized.append({
                        "plate": best_text,
                        "vehicle_class": cls_name,
                        "conf": float(best_conf),
                        "bbox": [x1, y1, x2, y2]
                    })

                    # database insertion (prevent frequent duplicates)
                    if self.db:
                        try:
                            recent = self.db.find_recent(best_text, within_seconds=15)
                        except Exception:
                            recent = []
                        if not recent:
                            try:
                                self.db.insert_plate(best_text, vehicle_class=cls_name, bbox=[x1,y1,x2,y2], frame_time=datetime.utcnow())
                                print(f"[{datetime.utcnow().isoformat()}] Logged plate: {best_text}")
                            except Exception as e:
                                print("DB insert failed:", e)
                else:
                    # fallback: show class+confidence
                    annotate_frame(frame_bgr, (x1, y1, x2, y2), f"{cls_name} ({conf:.2f})", color=(0,200,0))
            else:
                # non-plate object (vehicle etc.)
                annotate_frame(frame_bgr, (x1, y1, x2, y2), f"{cls_name} ({conf:.2f})", color=(255,0,0))

        return frame_bgr, recognized

# ---- GUI ----
class ANPR_GUI:
    def __init__(self, root):
        self.root = root
        self.root.title("ANPR — Live & Video Detection")
        self.root.geometry("1100x620")

        # detector (loaded lazily)
        self.detector = None

        # queues and threading
        self.frame_q = queue.Queue(maxsize=2)
        self.rec_q = queue.Queue(maxsize=64)
        self.worker = None
        self.stop_event = None

        self.build_ui()
        self.update_loop()

    def build_ui(self):
        top = ttk.Frame(self.root, padding=6)
        top.pack(fill="x")

        self.btn_live = ttk.Button(top, text="Detect Live", command=self.start_live)
        self.btn_live.pack(side="left", padx=4)

        self.btn_video = ttk.Button(top, text="Detect Video File", command=self.start_video)
        self.btn_video.pack(side="left", padx=4)

        self.btn_stop = ttk.Button(top, text="Stop", command=self.stop, state="disabled")
        self.btn_stop.pack(side="left", padx=4)

        self.btn_showdb = ttk.Button(top, text="Show DB (mongosh)", command=self.show_db)
        self.btn_showdb.pack(side="left", padx=4)

        self.status_var = tk.StringVar(value="Ready")
        ttk.Label(top, textvariable=self.status_var).pack(side="left", padx=12)

        # canvas for video
        self.canvas = tk.Canvas(self.root, width=880, height=540, bg="black")
        self.canvas.pack(side="left", padx=6, pady=6)

        # right panel: log of recognized plates
        right = ttk.Frame(self.root, padding=6)
        right.pack(side="left", fill="y")

        ttk.Label(right, text="Recognized (recent)").pack(anchor="w")
        self.listbox = tk.Listbox(right, width=36, height=28)
        self.listbox.pack()

        ttk.Label(right, text="Instructions:", font=("Segoe UI", 9, "bold")).pack(anchor="w", pady=(10,0))
        ttk.Label(right, text="1) Click 'Detect Live' to use webcam.\n2) Click 'Detect Video File' to analyze a .mp4\n3) 'Stop' will stop processing.\n4) Records saved to MongoDB (alpr_db -> plates).", wraplength=260).pack(anchor="w", pady=(0,6))

    def ensure_detector(self):
        if self.detector is None:
            self.status_var.set("Loading model & OCR (may take 10-30s)...")
            self.root.update_idletasks()
            try:
                self.detector = SimpleDetector(weights_path=YOLO_WEIGHTS, ocr_langs=('en',))
            except Exception as e:
                messagebox.showerror("Error", f"Failed to load detector: {e}")
                self.status_var.set("Failed to load model")
                raise

            self.status_var.set("Ready")

    def start_live(self):
        self.ensure_detector()
        self.start_processing(0)

    def start_video(self):
        self.ensure_detector()
        path = filedialog.askopenfilename(title="Select video file", filetypes=[("MP4 files","*.mp4"),("All files","*.*")])
        if not path:
            return
        self.start_processing(path)

    def start_processing(self, source):
        # disable buttons
        self.btn_live.config(state="disabled")
        self.btn_video.config(state="disabled")
        self.btn_stop.config(state="normal")
        self.status_var.set("Running...")
        # create stop event
        self.stop_event = threading.Event()

        # worker thread to read frames and run detector
        def worker_func():
            cap = cv2.VideoCapture(source)
            if not cap.isOpened():
                print("Cannot open source:", source)
                self.stop_event.set()
                return
            try:
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
            except Exception:
                pass

            while not self.stop_event.is_set():
                ret, frame = cap.read()
                if not ret:
                    break
                # optionally resize for speed (comment if you want full resolution)
                # frame = cv2.resize(frame, (1280, 720))

                annotated, recs = self.detector.process_frame(frame)
                # push frame to queue (drop old if needed)
                if self.frame_q.full():
                    try:
                        self.frame_q.get_nowait()
                    except queue.Empty:
                        pass
                self.frame_q.put(annotated)

                # push recognized items to rec_q
                for r in recs:
                    try:
                        self.rec_q.put_nowait((r["plate"], r["vehicle_class"], r["conf"], datetime.now().strftime("%Y-%m-%d %H:%M:%S")))
                    except queue.Full:
                        pass

                # small sleep to yield
                time.sleep(0.01)

            cap.release()
            self.stop_event.set()

        # ensure detector set
        if self.detector is None:
            messagebox.showerror("Error", "Detector not initialized")
            return

        self.worker = threading.Thread(target=worker_func, daemon=True)
        self.worker.start()

    def stop(self):
        if self.stop_event:
            self.stop_event.set()
        self.btn_live.config(state="normal")
        self.btn_video.config(state="normal")
        self.btn_stop.config(state="disabled")
        self.status_var.set("Stopped")

    def show_db(self):
        # open mongosh? We will inform how to open mongosh or open a simple window listing recent records
        try:
            # simple viewer using PlateDB
            db = PlateDB()
            recent = list(db.col.find().sort("date", -1).limit(200))
            win = tk.Toplevel(self.root)
            win.title("Recent Records")
            txt = tk.Text(win, wrap="none", width=120, height=30)
            txt.pack(fill="both", expand=True)
            for r in recent:
                txt.insert("end", f"{r.get('date')} | {r.get('plate')} | {r.get('vehicle_class')} | {r.get('bbox')}\n")
            return
        except Exception as e:
            messagebox.showinfo("DB", f"Could not fetch DB records: {e}")

    def update_loop(self):
        # show last frame if any
        try:
            frame = self.frame_q.get_nowait()
        except queue.Empty:
            frame = None

        if frame is not None:
            # convert BGR -> RGB -> PIL -> ImageTk
            img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            # resize to canvas size
            canvas_w = int(self.canvas['width'])
            canvas_h = int(self.canvas['height'])
            pil = Image.fromarray(img).resize((canvas_w, canvas_h))
            imgtk = ImageTk.PhotoImage(pil)
            # prevent GC
            self.canvas.imgtk = imgtk
            self.canvas.create_image(0, 0, anchor="nw", image=imgtk)

        # update listbox with recognized plates
        try:
            while True:
                plate, cls, conf, ts = self.rec_q.get_nowait()
                entry = f"{ts} | {plate} | {cls} | {conf:.2f}"
                # avoid duplicate at top
                if self.listbox.size() == 0 or self.listbox.get(0) != entry:
                    self.listbox.insert(0, entry)
                    if self.listbox.size() > 500:
                        self.listbox.delete(500, tk.END)
        except queue.Empty:
            pass

        # schedule next update
        self.root.after(30, self.update_loop)


if __name__ == "__main__":
    # ensure working directory is script's dir
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    root = tk.Tk()
    app = ANPR_GUI(root)
    root.mainloop()



#import threading
#import queue
#import time
#import os
#from datetime import datetime
#import re
#
#import cv2
#from PIL import Image, ImageTk
#import tkinter as tk
#from tkinter import ttk, filedialog, messagebox
#
#from ultralytics import YOLO
#import numpy as np
#import easyocr
#
#from config import YOLO_WEIGHTS, CONFIDENCE_THRES, IOU_THRES, PLATE_CLASS_NAME, MIN_PLATE_AREA
#from db import PlateDB
#from utils import crop_box, annotate_frame
#
## ---- Regex pattern for Indian vehicle number plates ----
#NUMBER_PLATE_REGEX = re.compile(r'^[A-Z]{2}\d{1,2}[A-Z]{1,2}\d{3,4}$')
#
#
#class SimpleDetector:
#    def __init__(self, weights_path=YOLO_WEIGHTS, ocr_langs=('en',)):
#        print("🚀 Loading YOLO model from", weights_path)
#        self.model = YOLO(weights_path)
#        self.model.conf = CONFIDENCE_THRES
#        self.model.iou = IOU_THRES
#
#        print("🔠 Loading EasyOCR reader...")
#        self.ocr_reader = easyocr.Reader(list(ocr_langs), gpu=False)
#
#        try:
#            self.db = PlateDB()
#            print("✅ Connected to MongoDB.")
#        except Exception as e:
#            print("⚠️ Warning: couldn't connect to MongoDB:", e)
#            self.db = None
#
#    def _get_class_name(self, cls_index):
#        try:
#            return self.model.names[int(cls_index)]
#        except Exception:
#            return str(cls_index)
#
#    def is_valid_plate(self, text):
#        cleaned = text.replace(" ", "").upper()
#        return bool(NUMBER_PLATE_REGEX.match(cleaned))
#
#    def process_frame(self, frame_bgr):
#        orig = frame_bgr.copy()
#        recognized = []
#
#        try:
#            results = self.model.predict(source=frame_bgr, conf=CONFIDENCE_THRES, iou=IOU_THRES, verbose=False)
#        except Exception as e:
#            print("YOLO predict error:", e)
#            return frame_bgr, recognized
#
#        if not results:
#            return frame_bgr, recognized
#
#        res = results[0]
#        if not hasattr(res, "boxes") or len(res.boxes) == 0:
#            return frame_bgr, recognized
#
#        for box in res.boxes:
#            try:
#                xyxy = box.xyxy[0].cpu().numpy()
#            except Exception:
#                continue
#
#            conf = float(box.conf[0]) if hasattr(box, 'conf') else 0.0
#            cls = int(box.cls[0]) if hasattr(box, 'cls') else 0
#            cls_name = self._get_class_name(cls)
#
#            x1, y1, x2, y2 = [int(v) for v in xyxy]
#            area = max(0, (x2 - x1) * (y2 - y1))
#            if area < MIN_PLATE_AREA:
#                continue
#
#            if PLATE_CLASS_NAME and cls_name.lower() == PLATE_CLASS_NAME.lower():
#                plate_crop = crop_box(orig, (x1, y1, x2, y2), pad=12)
#                if plate_crop.size == 0:
#                    continue
#
#                plate_crop_rgb = cv2.cvtColor(plate_crop, cv2.COLOR_BGR2RGB)
#
#                try:
#                    ocr_results = self.ocr_reader.readtext(plate_crop_rgb)
#                except Exception as e:
#                    print("EasyOCR error:", e)
#                    ocr_results = []
#
#                best_text, best_conf = "", 0.0
#                for (_, text, prob) in ocr_results:
#                    t = text.strip().upper().replace(" ", "")
#                    if prob > best_conf and len(t) > 0:
#                        best_conf, best_text = prob, t
#
#                if best_text:
#                    valid_plate = self.is_valid_plate(best_text)
#                    color = (0, 255, 0) if valid_plate else (0, 0, 255)
#                    annotate_frame(frame_bgr, (x1, y1, x2, y2), best_text, color=color)
#
#                    if valid_plate:
#                        recognized.append({
#                            "plate": best_text,
#                            "vehicle_class": cls_name,
#                            "conf": float(best_conf),
#                            "bbox": [x1, y1, x2, y2]
#                        })
#
#                        if self.db:
#                            try:
#                                recent = self.db.find_recent(best_text, within_seconds=15)
#                            except Exception:
#                                recent = []
#
#                            if not recent:
#                                try:
#                                    self.db.insert_plate(best_text, vehicle_class=cls_name,
#                                                        bbox=[x1, y1, x2, y2],
#                                                        frame_time=datetime.utcnow())
#                                    print(f"✅ Stored valid plate: {best_text}")
#                                except Exception as e:
#                                    print("DB insert failed:", e)
#                    else:
#                        print(f"❌ Ignored invalid plate: {best_text}")
#        return frame_bgr, recognized
#
#
## ---- GUI ----
#class ANPR_GUI:
#    def __init__(self, root):
#        self.root = root
#        self.root.title("ANPR — Live & Video Detection")
#        self.root.geometry("1100x620")
#
#        self.detector = None
#        self.frame_q = queue.Queue(maxsize=2)
#        self.rec_q = queue.Queue(maxsize=64)
#        self.worker = None
#        self.stop_event = None
#
#        self.build_ui()
#        self.update_loop()
#
#    def build_ui(self):
#        top = ttk.Frame(self.root, padding=6)
#        top.pack(fill="x")
#
#        self.btn_live = ttk.Button(top, text="Detect Live", command=self.start_live)
#        self.btn_live.pack(side="left", padx=4)
#
#        self.btn_video = ttk.Button(top, text="Detect Video File", command=self.start_video)
#        self.btn_video.pack(side="left", padx=4)
#
#        self.btn_stop = ttk.Button(top, text="Stop", command=self.stop, state="disabled")
#        self.btn_stop.pack(side="left", padx=4)
#
#        self.status_var = tk.StringVar(value="Ready")
#        ttk.Label(top, textvariable=self.status_var).pack(side="left", padx=12)
#
#        self.canvas = tk.Canvas(self.root, width=880, height=540, bg="black")
#        self.canvas.pack(side="left", padx=6, pady=6)
#
#        right = ttk.Frame(self.root, padding=6)
#        right.pack(side="left", fill="y")
#
#        ttk.Label(right, text="Recognized Plates (Valid Only)").pack(anchor="w")
#        self.listbox = tk.Listbox(right, width=36, height=28)
#        self.listbox.pack()
#
#    def ensure_detector(self):
#        if self.detector is None:
#            self.status_var.set("Loading model & OCR (please wait)...")
#            self.root.update_idletasks()
#            try:
#                self.detector = SimpleDetector(weights_path=YOLO_WEIGHTS, ocr_langs=('en',))
#            except Exception as e:
#                messagebox.showerror("Error", f"Failed to load detector: {e}")
#                self.status_var.set("Error loading model")
#                raise
#            self.status_var.set("Ready")
#
#    def start_live(self):
#        self.ensure_detector()
#        self.start_processing(0)
#
#    def start_video(self):
#        self.ensure_detector()
#        path = filedialog.askopenfilename(title="Select video",
#                                          filetypes=[("Video files", "*.mp4 *.avi"), ("All files", "*.*")])
#        if not path:
#            return
#        self.start_processing(path)
#
#    def start_processing(self, source):
#        self.btn_live.config(state="disabled")
#        self.btn_video.config(state="disabled")
#        self.btn_stop.config(state="normal")
#        self.status_var.set("Running...")
#        self.stop_event = threading.Event()
#
#        def worker_func():
#            cap = cv2.VideoCapture(source)
#            if not cap.isOpened():
#                self.stop_event.set()
#                return
#
#            while not self.stop_event.is_set():
#                ret, frame = cap.read()
#                if not ret:
#                    break
#
#                annotated, recs = self.detector.process_frame(frame)
#                if self.frame_q.full():
#                    try:
#                        self.frame_q.get_nowait()
#                    except queue.Empty:
#                        pass
#                self.frame_q.put(annotated)
#
#                for r in recs:
#                    try:
#                        self.rec_q.put_nowait((r["plate"], r["vehicle_class"], r["conf"],
#                                               datetime.now().strftime("%H:%M:%S")))
#                    except queue.Full:
#                        pass
#                time.sleep(0.01)
#
#            cap.release()
#            self.stop_event.set()
#
#        self.worker = threading.Thread(target=worker_func, daemon=True)
#        self.worker.start()
#
#    def stop(self):
#        if self.stop_event:
#            self.stop_event.set()
#        self.btn_live.config(state="normal")
#        self.btn_video.config(state="normal")
#        self.btn_stop.config(state="disabled")
#        self.status_var.set("Stopped")
#
#    def update_loop(self):
#        try:
#            frame = self.frame_q.get_nowait()
#        except queue.Empty:
#            frame = None
#
#        if frame is not None:
#            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
#            img = Image.fromarray(frame_rgb)
#            img_tk = ImageTk.PhotoImage(img)
#            self.canvas.create_image(0, 0, anchor="nw", image=img_tk)
#            self.canvas.image = img_tk
#
#        try:
#            while True:
#                plate, vclass, conf, t = self.rec_q.get_nowait()
#                self.listbox.insert(0, f"[{t}] {plate} ({vclass}) {conf:.2f}")
#        except Exception:
#            pass
#
#        self.root.after(30, self.update_loop)
#
#
#if __name__ == "__main__":
#    root = tk.Tk()
#    app = ANPR_GUI(root)
#    root.mainloop()
#
#