# YOLO11 Smart Image Detector

A desktop application built with Python and YOLO (Ultralytics) for object detection.

## Features
- Select any image
- Run object detection
- View detected objects
- Generate a detection report
- Save annotated image

## Tech Stack
- Python
- Ultralytics YOLO
- Tkinter (GUI)
- Pillow

## Installation

```bash
pip install -r requirements.txt

## RUN THIS FILE
python gui_app.py

# YOLO11 Smart Image Detector

A desktop GUI application built with Python and YOLO (Ultralytics) for real-time object detection on images, featuring an interactive interface, adjustable detection settings, and detailed detection reports.

---

## 🚀 Features

### 🖼️ Image Detection
- Load any image (JPG, PNG, WEBP, etc.)
- Run object detection using YOLO11 models
- View **original vs detected image side-by-side**

---

### ⚙️ Advanced Detection Controls
You can fine-tune detection behavior directly from the GUI:

| Setting | Description |
|--------|------------|
| **Model** | Choose between YOLO11 variants (n, s, m, l, x) |
| **Confidence** | Minimum confidence threshold for detections |
| **IoU** | Controls overlap filtering (Non-Max Suppression) |
| **Image Size** | Resolution used for detection (higher = more accurate but slower) |
| **Augment** | Improves detection on complex images |
| **Agnostic NMS** | Ignores class differences when filtering overlapping boxes |

---

### 📊 Detection Report (NEW)
The application now generates a **detailed, scrollable detection report**.

#### Includes:
- Total number of detected objects
- Object count per class (e.g. `dog: 2`, `cat: 1`)
- Confidence score for each detection
- Bounding box coordinates
- Object size (width & height)
- Helpful tuning tips

---

### 📜 Scrollable Report UI (FIXED)
- The detection report is now fully scrollable
- Supports large outputs with many detections
- Automatically updates after each detection

---

### 💾 Export Options
- Save detection report as `.txt`
- Open output folder with detected images

---

## 🧠 How Detection Works (Step-by-Step)

### 1. Select Image
Click: Choose any image from your computer.

---

### 2. Configure Detection Settings

#### 🔹 Model Selection
- `yolo11n.pt` → Fast, less accurate
- `yolo11x.pt` → Slow, very accurate (recommended for complex scenes)

#### 🔹 Confidence Threshold
- Lower (0.10–0.20): Detects more objects (but more false positives)
- Higher (0.30–0.50): Cleaner results, fewer detections

#### 🔹 IoU Threshold
- Lower → keeps more overlapping boxes
- Higher → removes duplicates aggressively

#### 🔹 Image Size
- 640 → fast
- 1280–1920 → more precise detection

---

### 3. Run Detection
Click:
The app will:
- Process the image
- Display detected objects with bounding boxes
- Generate a detailed report

---

### 4. Analyze Results

#### 🖼️ Detected Image
- Shows labeled objects with confidence scores

#### 📊 Detection Report
Example:
The app will:
- Process the image
- Display detected objects with bounding boxes
- Generate a detailed report

---

### 4. Analyze Results

#### 🖼️ Detected Image
- Shows labeled objects with confidence scores

#### 📊 Detection Report
Example:
---

### 5. Save or Export
- Click **Save Report** → saves `.txt`
- Click **Open Output Folder** → view detected images

---

## 🧪 Best Settings (Recommended)

For crowded or complex images:

---

## ⚠️ Common Issues & Fixes

### ❌ Missing Objects
- Lower confidence (0.10–0.15)
- Increase image size
- Use larger model (yolo11x)

---

### ❌ Wrong Detection (e.g. cat instead of dog)
- Increase confidence slightly (0.25–0.35)
- Disable augment

---

### ❌ Too Many Boxes
- Increase IoU (0.5–0.7)
- Increase confidence

---

## 🛠️ Installation

```bash
pip install ultralytics pillow