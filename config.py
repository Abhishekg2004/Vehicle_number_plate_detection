# config.py
# Edit these values to match your environment

# path to your YOLOv8 weights (local)
YOLO_WEIGHTS = "best.pt"  # put your custom YOLOv8 weights in project folder

# If YOLO class names differ, set the name used for license plate detection
# Either the model directly detects class 'license_plate' OR detects vehicles + plate. 
# We will match class names returned by the model to this string.
PLATE_CLASS_NAME = "license_plate"  

# If your model only detects vehicles and 'plate' is a separate class index,
# set PLATE_CLASS_NAME accordingly.

# Camera/video settings
VIDEO_SOURCE = 0      # use 0 for default webcam, or 'path/to/video.mp4'

# Confidence threshold for detections
CONFIDENCE_THRES = 0.35

# NMS IoU threshold
IOU_THRES = 0.45

# Minimum plate box area (optional filter)
MIN_PLATE_AREA = 1000

# PaddleOCR settings
OCR_USE_GPU = False   # set True if paddlepaddle GPU wheel is installed and GPU available
OCR_LANGS = "en"      # languages, e.g., 'en', 'ch', or 'en|kp' etc.

# MongoDB settings
MONGO_URI = "mongodb://localhost:27017"
MONGO_DB = "alpr_db"
MONGO_COLLECTION = "plates"

# Save annotated output frames to disk?
SAVE_OUTPUT = False
OUTPUT_DIR = "output_frames"
