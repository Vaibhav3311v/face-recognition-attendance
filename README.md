# Face Recognition Attendance System

A simple AI-powered attendance system that uses your webcam to detect and recognize faces, then automatically marks attendance in a CSV file.

## Features

- **Real-time Face Detection** using OpenCV Haar Cascade
- **Face Recognition** using LBPH (Local Binary Patterns Histograms)
- **Automatic Attendance** logged to CSV (no duplicates per day)
- **Add New Face** capture multiple photos directly from webcam
- **View Attendance** see today's attendance log in a table
- **Simple GUI** easy-to-use Tkinter interface

## Setup

### 1. Install Dependencies

```bash
pip install opencv-contrib-python numpy Pillow
```

### 2. Run the App

```bash
python main.py
```

## How to Use

1. **Add Faces** - Click "Add New Face", enter name, then press SPACE to capture 5-10 photos. Press ESC when done.
2. **Start Attendance** - Click "Start Attendance" to begin face recognition
3. **Attendance is Logged** - When a known face is detected, it's automatically marked in `attendance.csv`
4. **View Records** - Click "View Attendance" to see today's log

## Project Structure

```
faces/              # Each person gets a subfolder with their photos
  John/
    John_1.jpg
    John_2.jpg
  Alice/
    Alice_1.jpg
attendance.csv      # Auto-generated attendance log
main.py             # Main application
trainer.yml         # Auto-generated trained model
```

## Requirements

- Python 3.7+
- Webcam
- Windows/Mac/Linux
