# utils.py
import cv2
import numpy as np

def xyxy_to_xywh(xyxy):
    x1, y1, x2, y2 = xyxy
    w = x2 - x1
    h = y2 - y1
    return [int(x1), int(y1), int(w), int(h)]

def crop_box(frame, box, pad=5):
    """
    Crop box from frame. box in xyxy (x1,y1,x2,y2).
    Returns cropped image (BGR).
    """
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in box]
    x1 = max(x1 - pad, 0)
    y1 = max(y1 - pad, 0)
    x2 = min(x2 + pad, w-1)
    y2 = min(y2 + pad, h-1)
    return frame[y1:y2, x1:x2].copy()

def annotate_frame(frame, bbox, label, color=(0,255,0), thickness=2):
    """
    bbox: [x1,y1,x2,y2]
    """
    x1, y1, x2, y2 = [int(v) for v in bbox]
    cv2.rectangle(frame, (x1,y1), (x2,y2), color, thickness)
    # label background
    (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(frame, (x1,y1-th-6), (x1+tw+6, y1), color, -1)
    cv2.putText(frame, label, (x1+3, y1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,0,0), 1, cv2.LINE_AA)

def draw_text_on_frame(frame, text, position=(10,30)):
    cv2.putText(frame, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,0), 2, cv2.LINE_AA)
