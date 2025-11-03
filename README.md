# Real-Time Vehicle Number Plate Detection + OCR + MongoDB

## Overview
This project detects number plates in a video stream using YOLOv8 and extracts text using PaddleOCR. Detected plates are logged to MongoDB with timestamps and vehicle class.

## Setup

1. Create Python virtual environment (recommended)
   ```bash
   python3 -m venv venv
   source venv/bin/activate    # Windows: venv\Scripts\activate
