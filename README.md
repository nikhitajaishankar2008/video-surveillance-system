## 📌 Project Overview
This project is an AI-based video surveillance system that performs real-time object detection and basic tracking using the YOLOv8 model. It is designed to detect and monitor objects such as people in video streams or webcam input.

The system demonstrates how modern computer vision techniques can be applied to surveillance, security, and monitoring applications.

---

## 🚀 Features
- Real-time object detection using YOLOv8
- Basic object tracking
- Modular Python scripts for clarity
- Easy to extend for alerts, logging, or analytics

---

## 🛠️ Technologies Used
- Python
- OpenCV
- YOLOv8 (Ultralytics)
- NumPy

---

## 📂 Project Structure
## Project Structure

video-surveillance-system/
├── basic_detection.py        # Simple object detection
├── object_tracking.py        # Object tracking logic
├── surveillance_system.py    # Integrated surveillance system
├── understand_detection.py   # Detection explanation/demo
├── .gitignore
└── README.md
## ⚙️ Setup Instructions

### 1️⃣ Clone the repository
```bash
git clone https://github.com/nikhitaJashankar2008/video-surveillance-system.git
cd video-surveillance-system
##Install dependencies
Copy code
Bash
pip install ultralytics opencv-python numpy
##3️⃣ Download YOLOv8 weights
Due to GitHub file size limits, the YOLOv8 model file is not included in the repository.
Download it manually:
Copy code
Bash
yolo download model=yolov8n.pt
Place yolov8n.pt in the project root directory.
How to Run
Copy code
Bash
python surveillance_system.py
(You may need to change the video source inside the script to use a webcam or video file.)
🧠 Use Cases
Smart surveillance systems
Security monitoring
Crowd analysis (basic)
Computer vision learning projects
