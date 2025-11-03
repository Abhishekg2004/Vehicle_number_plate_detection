# Real-Time Vehicle Number Plate Detection + OCR + MongoDB

## Overview
This project detects number plates in a video stream using YOLOv8 and extracts text using PaddleOCR. Detected plates are logged to MongoDB with timestamps and vehicle class.
---

## 🚗 Project Overview

**Goal:**
Detect **multiple vehicle number plates** (live or from video), extract the **number text** using OCR, validate the plate format to reduce false detections, and store the valid detections in a **MongoDB database** — all from a simple **Tkinter-based GUI**.

---

## 🧠 Technologies Used

### 1. **YOLOv8 (Ultralytics)**

* Used for **object detection** — detects number plates in each frame.
* Model loaded from a trained weights file (`best.pt` or similar).
* High-speed, deep-learning-based real-time detector.

### 2. **EasyOCR**

* Used for **Optical Character Recognition** (reading text from detected plates).
* Extracts alphanumeric text from plate regions cropped from YOLO results.
* Returns recognized text + confidence score.

### 3. **OpenCV (cv2)**

* Used for **video handling**, frame-by-frame processing, drawing bounding boxes, and pre-processing.
* Handles both **live camera feed** (`source=0`) and **video files**.

### 4. **Tkinter (Python GUI Library)**

* Provides a **user-friendly interface** with buttons to:

  * Detect from live webcam.
  * Detect from a recorded video.
  * Stop detection.
  * View saved records from MongoDB.
* Displays the live annotated feed and recognized plates.

### 5. **MongoDB (Database)**

* Stores recognized plate data:

  * Plate number
  * Vehicle class
  * Confidence score
  * Detection time
  * Bounding box coordinates
* Prevents duplicate storage within a short time window (e.g., 15 seconds).

### 6. **Threading + Queue (Concurrency)**

* Ensures the GUI remains responsive.
* Detection runs on a **background thread**, while results are safely sent to the GUI using **thread-safe queues**.

---

## ⚙️ Project File Structure

```
📁 yolov8/
├── ui_detection.py        ← Main GUI + detection controller
├── config.py              ← All constants and settings (thresholds, DB URI, etc.)
├── db.py                  ← MongoDB database helper (PlateDB class)
├── utils.py               ← Helper functions (crop_box, annotate_frame)
├── best.pt                ← YOLOv8 trained weights
```

---

## 🧩 How It Works — Step-by-Step

1. **User starts the app**

   ```bash
   python ui_detection.py
   ```

   Tkinter GUI opens.

2. **Choose mode**

   * Click **Detect Live** → starts webcam.
   * Click **Detect Video File** → select `.mp4` file.

3. **Frame Processing**

   * Frames are continuously captured from the camera or video.
   * YOLOv8 detects number plate bounding boxes.
   * Detected region is cropped and sent to EasyOCR.
   * OCR extracts text → validated using regex pattern (in next enhancement).
   * If valid plate:

     * Green bounding box drawn.
     * Record saved to MongoDB (if not duplicate).
     * Plate shown in the right-hand log window.

4. **Stop Anytime**

   * Press “Stop” to terminate detection thread gracefully.

5. **Show Database**

   * Opens a new window showing the most recent saved records.

---

## ✅ Future Enhancements (Optional)

* ✅ **Add regex-based validation** for Indian license plate format (e.g., `^[A-Z]{2}\d{2}[A-Z]{2}\d{4}$`).
* ✅ **Green box** for valid detections, **red box** for rejected ones.
* 🧮 Add confidence filters (ignore text below 0.8 OCR confidence).
* 📦 Add export to CSV or view in a web dashboard.

---

## 💡 In Simple Terms

This project detects **vehicle number plates in real time**, reads their **numbers using OCR**, filters out **invalid detections**, and saves correct ones in **MongoDB**, with a **friendly GUI** to control everything.

---
