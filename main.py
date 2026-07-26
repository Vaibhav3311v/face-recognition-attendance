"""
Face Recognition Attendance System
===================================
AI-powered attendance using OpenCV's Haar Cascade + LBPH Face Recognizer.
- Detects faces in real-time via webcam
- Recognizes known faces trained from the 'faces/' folder
- Logs attendance (name, date, time) to attendance.csv
- Simple Tkinter GUI

Uses ONLY OpenCV (no dlib/face_recognition needed).
"""

import cv2
import os
import csv
import numpy as np
import tkinter as tk
from tkinter import ttk, messagebox, simpledialog
from PIL import Image, ImageTk
from datetime import datetime
import threading

# ──────────────────────────────────────────────
# PATHS & CONFIG
# ──────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
FACES_DIR = os.path.join(BASE_DIR, "faces")
SNAPSHOTS_DIR = os.path.join(BASE_DIR, "snapshots")
ATTENDANCE_FILE = os.path.join(BASE_DIR, "attendance.csv")
TRAINER_FILE = os.path.join(BASE_DIR, "trainer.yml")

os.makedirs(FACES_DIR, exist_ok=True)
os.makedirs(SNAPSHOTS_DIR, exist_ok=True)

# Load Haar Cascade for face detection
CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
face_cascade = cv2.CascadeClassifier(CASCADE_PATH)


# ──────────────────────────────────────────────
# FACE TRAINER – trains LBPH recognizer
# ──────────────────────────────────────────────
class FaceTrainer:
    """Manages face data and trains the LBPH recognizer."""

    def __init__(self):
        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.label_map = {}   # id -> name
        self.name_map = {}    # name -> id
        self.is_trained = False

    def get_people(self):
        """Get list of people (subdirectories in faces/)."""
        if not os.path.exists(FACES_DIR):
            return []
        return [d for d in os.listdir(FACES_DIR)
                if os.path.isdir(os.path.join(FACES_DIR, d))]

    def train(self):
        """Train recognizer from all face images in faces/ subfolders."""
        faces = []
        labels = []
        self.label_map = {}
        self.name_map = {}
        self.is_trained = False
        label_id = 0

        people = self.get_people()
        if not people:
            return 0

        for person_name in people:
            person_dir = os.path.join(FACES_DIR, person_name)
            self.label_map[label_id] = person_name
            self.name_map[person_name] = label_id

            valid_ext = ('.jpg', '.jpeg', '.png', '.bmp', '.webp')
            for img_name in os.listdir(person_dir):
                if not img_name.lower().endswith(valid_ext):
                    continue

                img_path = os.path.join(person_dir, img_name)
                try:
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    if img is None:
                        continue
                    detected = face_cascade.detectMultiScale(
                        img, scaleFactor=1.1, minNeighbors=5, minSize=(50, 50)
                    )
                    for (x, y, w, h) in detected:
                        face_roi = cv2.resize(img[y:y+h, x:x+w], (200, 200))
                        faces.append(face_roi)
                        labels.append(label_id)
                except Exception as e:
                    print(f"  Error: {img_path}: {e}")

            label_id += 1

        if len(faces) == 0:
            return 0

        self.recognizer = cv2.face.LBPHFaceRecognizer_create()
        self.recognizer.train(faces, np.array(labels))
        self.recognizer.write(TRAINER_FILE)
        self.is_trained = True
        return len(self.label_map)

    def predict(self, face_gray):
        """Predict who a face belongs to. Returns (name, confidence)."""
        if not self.is_trained:
            return "Unknown", 0
        try:
            face_resized = cv2.resize(face_gray, (200, 200))
            label_id, confidence = self.recognizer.predict(face_resized)
            # LBPH confidence: lower = better match. < 80 is good.
            if confidence < 80:
                name = self.label_map.get(label_id, "Unknown")
                return name, round(100 - confidence, 1)
            else:
                return "Unknown", 0
        except Exception:
            return "Unknown", 0


# ──────────────────────────────────────────────
# ATTENDANCE LOGGER – handles CSV & Face Snapshots
# ──────────────────────────────────────────────
class AttendanceLogger:
    """Handles writing attendance records (Check-In, Check-Out, & Face Snapshots) to CSV."""

    def __init__(self):
        self.records_today = {}
        self._load_today_records()

    @property
    def marked_today(self):
        return set(self.records_today.keys())

    def _load_today_records(self):
        today = datetime.now().strftime("%Y-%m-%d")
        self.records_today = {}
        if not os.path.exists(ATTENDANCE_FILE):
            return
        try:
            with open(ATTENDANCE_FILE, "r", newline="", encoding="utf-8") as f:
                reader = csv.reader(f)
                header = next(reader, None)
                for row in reader:
                    if not row:
                        continue
                    if len(row) >= 2 and row[1] == today:
                        name = row[0]
                        check_in = row[2] if len(row) > 2 else ""
                        check_out = row[3] if len(row) > 3 else ""
                        status = row[4] if len(row) > 4 else "Present"
                        snapshot = row[5] if len(row) > 5 else ""
                        self.records_today[name] = {
                            "name": name,
                            "date": today,
                            "check_in": check_in,
                            "check_out": check_out,
                            "status": status,
                            "snapshot": snapshot
                        }
        except Exception as e:
            print(f"Error loading attendance records: {e}")

    def _save_snapshot(self, name, frame, action="checkin"):
        if frame is None:
            return ""
        try:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{name}_{action}_{timestamp}.jpg"
            filepath = os.path.join(SNAPSHOTS_DIR, filename)
            cv2.imwrite(filepath, frame)
            return filepath
        except Exception as e:
            print(f"Error saving snapshot for {name}: {e}")
            return ""

    def mark_check_in(self, name, frame=None):
        """Mark Check-In for name. Returns (success, message)."""
        today = datetime.now().strftime("%Y-%m-%d")
        now = datetime.now().strftime("%H:%M:%S")

        if name in self.records_today and self.records_today[name].get("check_in"):
            return False, f"'{name}' has already checked in today."

        snapshot_path = self._save_snapshot(name, frame, "checkin")
        record = {
            "name": name,
            "date": today,
            "check_in": now,
            "check_out": "",
            "status": "Checked-In",
            "snapshot": snapshot_path
        }
        self.records_today[name] = record
        self._rewrite_csv()
        return True, f"Checked-In '{name}' at {now}"

    def mark_check_out(self, name, frame=None):
        """Mark Check-Out for name. Returns (success, message)."""
        today = datetime.now().strftime("%Y-%m-%d")
        now = datetime.now().strftime("%H:%M:%S")

        if name not in self.records_today or not self.records_today[name].get("check_in"):
            return False, f"'{name}' has not checked in today yet."

        if self.records_today[name].get("check_out"):
            return False, f"'{name}' has already checked out today."

        out_snapshot = self._save_snapshot(name, frame, "checkout")
        if not out_snapshot:
            out_snapshot = self.records_today[name].get("snapshot", "")

        self.records_today[name]["check_out"] = now
        self.records_today[name]["status"] = "Checked-Out"
        self.records_today[name]["snapshot"] = out_snapshot
        self._rewrite_csv()
        return True, f"Checked-Out '{name}' at {now}"

    def mark_attendance(self, name, mode="check_in", frame=None):
        """Backward compatible helper method for single-argument or mode calls."""
        if mode == "check_out":
            success, _ = self.mark_check_out(name, frame)
            return success
        else:
            success, _ = self.mark_check_in(name, frame)
            return success

    def _rewrite_csv(self):
        """Persists records to CSV."""
        today = datetime.now().strftime("%Y-%m-%d")
        all_rows = []

        if os.path.exists(ATTENDANCE_FILE):
            try:
                with open(ATTENDANCE_FILE, "r", newline="", encoding="utf-8") as f:
                    reader = csv.reader(f)
                    header = next(reader, None)
                    for row in reader:
                        if len(row) >= 2 and row[1] != today:
                            all_rows.append(row)
            except Exception:
                pass

        for rec in self.records_today.values():
            all_rows.append([
                rec["name"],
                rec["date"],
                rec["check_in"],
                rec["check_out"],
                rec["status"],
                rec["snapshot"]
            ])

        with open(ATTENDANCE_FILE, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["Name", "Date", "CheckIn_Time", "CheckOut_Time", "Status", "Snapshot_Path"])
            writer.writerows(all_rows)

    def get_today_records(self):
        """Returns today's attendance records."""
        return [
            [
                rec["name"],
                rec["date"],
                rec["check_in"] or "-",
                rec["check_out"] or "-",
                rec["status"],
                rec["snapshot"]
            ]
            for rec in self.records_today.values()
        ]


# ──────────────────────────────────────────────
# MAIN APPLICATION GUI
# ──────────────────────────────────────────────
class AttendanceApp:

    def __init__(self, root):
        self.root = root
        self.root.title("Face Recognition Attendance System")
        self.root.geometry("1080x700")
        self.root.configure(bg="#1a1a2e")
        self.root.resizable(True, True)

        self.is_running = False
        self.capture = None
        self.trainer = FaceTrainer()
        self.logger = AttendanceLogger()
        self.current_faces = []

        self._build_ui()
        self._reload_and_train()
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

    # ────────── UI BUILDING ──────────

    def _build_ui(self):
        # Title
        title_frame = tk.Frame(self.root, bg="#16213e", pady=12)
        title_frame.pack(fill=tk.X)

        tk.Label(title_frame, text="Face Recognition Attendance System",
                 font=("Segoe UI", 18, "bold"), fg="#e94560",
                 bg="#16213e").pack()
        tk.Label(title_frame,
                 text="Detect faces  |  Recognize identity  |  Check-In & Check-Out with Face Snapshot",
                 font=("Segoe UI", 10), fg="#a0a0b0",
                 bg="#16213e").pack()

        # Main content
        content = tk.Frame(self.root, bg="#1a1a2e")
        content.pack(fill=tk.BOTH, expand=True, padx=15, pady=10)

        # Video
        video_frame = tk.Frame(content, bg="#0f3460", bd=2, relief=tk.RIDGE)
        video_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 8))

        self.video_label = tk.Label(video_frame,
                                    text="Camera Feed\n\nClick 'Start Live Camera' to begin",
                                    font=("Segoe UI", 14), fg="#a0a0b0",
                                    bg="#0f3460", justify=tk.CENTER)
        self.video_label.pack(fill=tk.BOTH, expand=True)

        # Right panel
        right = tk.Frame(content, bg="#1a1a2e", width=300)
        right.pack(side=tk.RIGHT, fill=tk.Y, padx=(8, 0))
        right.pack_propagate(False)

        tk.Label(right, text="Controls", font=("Segoe UI", 13, "bold"),
                 fg="#e94560", bg="#1a1a2e", anchor="w").pack(fill=tk.X, pady=(0, 6))

        # Mode Selection Box
        mode_frame = tk.LabelFrame(right, text=" Attendance Mode ",
                                   font=("Segoe UI", 9, "bold"), fg="#e94560",
                                   bg="#1a1a2e", padx=5, pady=5)
        mode_frame.pack(fill=tk.X, pady=(0, 8))

        self.mode_var = tk.StringVar(value="check_in")

        tk.Radiobutton(mode_frame, text="🟢 Check-In", value="check_in",
                       variable=self.mode_var, bg="#1a1a2e", fg="#00b894",
                       selectcolor="#16213e", font=("Segoe UI", 9, "bold"),
                       activebackground="#1a1a2e", activeforeground="#00b894",
                       cursor="hand2").pack(side=tk.LEFT, expand=True)

        tk.Radiobutton(mode_frame, text="🚪 Check-Out", value="check_out",
                       variable=self.mode_var, bg="#1a1a2e", fg="#e17055",
                       selectcolor="#16213e", font=("Segoe UI", 9, "bold"),
                       activebackground="#1a1a2e", activeforeground="#e17055",
                       cursor="hand2").pack(side=tk.RIGHT, expand=True)

        btn_kw = dict(font=("Segoe UI", 10), width=24, cursor="hand2",
                      bd=0, relief=tk.FLAT, pady=6)

        self.mark_in_btn = tk.Button(right, text="📸  Mark Check-In",
                                     bg="#00b894", fg="white",
                                     activebackground="#00a884",
                                     command=lambda: self._mark_attendance_action("check_in"), **btn_kw)
        self.mark_in_btn.pack(pady=3)

        self.mark_out_btn = tk.Button(right, text="🚪  Mark Check-Out",
                                      bg="#e17055", fg="white",
                                      activebackground="#d63031",
                                      command=lambda: self._mark_attendance_action("check_out"), **btn_kw)
        self.mark_out_btn.pack(pady=3)

        self.start_btn = tk.Button(right, text="▶  Start Live Camera",
                                   bg="#0984e3", fg="white",
                                   activebackground="#0873c7",
                                   command=self._start_attendance, **btn_kw)
        self.start_btn.pack(pady=3)

        self.stop_btn = tk.Button(right, text="⏹  Stop Live Camera",
                                  bg="#d63031", fg="white",
                                  activebackground="#c0392b",
                                  command=self._stop_attendance,
                                  state=tk.DISABLED, **btn_kw)
        self.stop_btn.pack(pady=3)

        tk.Frame(right, bg="#333", height=1).pack(fill=tk.X, pady=8)

        self.add_btn = tk.Button(right, text="👤  Add New Face",
                                 bg="#6c5ce7", fg="white",
                                 activebackground="#5f4dd0",
                                 command=self._add_new_face, **btn_kw)
        self.add_btn.pack(pady=3)

        self.view_btn = tk.Button(right, text="📋  View Attendance Log",
                                  bg="#0984e3", fg="white",
                                  activebackground="#0873c7",
                                  command=self._view_attendance, **btn_kw)
        self.view_btn.pack(pady=3)

        self.reload_btn = tk.Button(right, text="🔄  Reload & Train Model",
                                    bg="#fdcb6e", fg="#2d3436",
                                    activebackground="#f0c040",
                                    command=self._reload_and_train, **btn_kw)
        self.reload_btn.pack(pady=3)

        tk.Frame(right, bg="#333", height=1).pack(fill=tk.X, pady=8)

        # Status
        self.status_label = tk.Label(right, text="Status: Ready",
                                     font=("Segoe UI", 10), fg="#00b894",
                                     bg="#1a1a2e", anchor="w")
        self.status_label.pack(fill=tk.X, pady=2)

        self.faces_label = tk.Label(right, text="Known people: 0",
                                    font=("Segoe UI", 9), fg="#a0a0b0",
                                    bg="#1a1a2e", anchor="w")
        self.faces_label.pack(fill=tk.X, pady=1)

        self.today_label = tk.Label(right, text="Records today: 0",
                                    font=("Segoe UI", 9), fg="#a0a0b0",
                                    bg="#1a1a2e", anchor="w")
        self.today_label.pack(fill=tk.X, pady=1)

        # Log
        tk.Label(right, text="Live Log", font=("Segoe UI", 10, "bold"),
                 fg="#e94560", bg="#1a1a2e", anchor="w").pack(fill=tk.X, pady=(10, 3))

        self.log_text = tk.Text(right, height=6, bg="#0f3460", fg="#dfe6e9",
                                font=("Consolas", 8), relief=tk.FLAT,
                                state=tk.DISABLED, wrap=tk.WORD)
        self.log_text.pack(fill=tk.BOTH, expand=True)

    # ────────── HELPERS ──────────

    def _log(self, msg):
        self.log_text.config(state=tk.NORMAL)
        ts = datetime.now().strftime("%H:%M:%S")
        self.log_text.insert(tk.END, f"[{ts}] {msg}\n")
        self.log_text.see(tk.END)
        self.log_text.config(state=tk.DISABLED)

    def _set_status(self, text, color="#00b894"):
        self.status_label.config(text=f"Status: {text}", fg=color)

    # ────────── ACTIONS ──────────

    def _mark_attendance_action(self, mode="check_in"):
        """Manually mark Check-In or Check-Out for detected face or via name prompt."""
        action_title = "Check-In" if mode == "check_in" else "Check-Out"
        marked_any = False

        if self.is_running and self.current_faces:
            for face in self.current_faces:
                label = face[4]
                if label != "Unknown":
                    name = label.split(" (")[0]
                    face_roi = face[6] if len(face) > 6 else None
                    if mode == "check_in":
                        success, msg = self.logger.mark_check_in(name, frame=face_roi)
                    else:
                        success, msg = self.logger.mark_check_out(name, frame=face_roi)

                    if success:
                        self._log(f"{action_title}: {name}")
                        self._update_today_count()
                        messagebox.showinfo(f"{action_title} Success", msg)
                    else:
                        messagebox.showinfo(f"{action_title} Status", msg)
                    marked_any = True

        if marked_any:
            return

        people = self.trainer.get_people()
        if not people:
            messagebox.showwarning("No People", "No registered faces found.\nPlease add faces using 'Add New Face' first.")
            return

        name = simpledialog.askstring(action_title,
                                      f"Enter person's name for {action_title}:\n(Known: {', '.join(people)})",
                                      parent=self.root)
        if name and name.strip():
            name = name.strip()
            if mode == "check_in":
                success, msg = self.logger.mark_check_in(name)
            else:
                success, msg = self.logger.mark_check_out(name)

            if success:
                self._log(f"Manually {action_title}: {name}")
                self._update_today_count()
                messagebox.showinfo("Success", msg)
            else:
                messagebox.showinfo("Info", msg)

    def _reload_and_train(self):
        self._log("Loading & training faces...")
        count = self.trainer.train()
        self.faces_label.config(text=f"Known people: {count}")
        if count == 0:
            self._log("No faces found. Add faces first!")
            self._set_status("No faces loaded", "#fdcb6e")
        else:
            names = ", ".join(self.trainer.label_map.values())
            self._log(f"Trained {count} person(s): {names}")
            self._set_status("Ready", "#00b894")

    def _start_attendance(self):
        if not self.trainer.is_trained:
            messagebox.showwarning("No Faces",
                                   "No known faces loaded!\n\n"
                                   "Use 'Add New Face' to capture faces first.")
            return

        self.is_running = True
        self.start_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self._set_status("Running...", "#00b894")
        self._log("Starting webcam...")

        t = threading.Thread(target=self._recognition_loop, daemon=True)
        t.start()

    def _stop_attendance(self):
        self.is_running = False
        self.start_btn.config(state=tk.NORMAL)
        self.stop_btn.config(state=tk.DISABLED)
        self._set_status("Stopped", "#fdcb6e")
        self._log("Stopped.")

        if self.capture is not None:
            self.capture.release()
            self.capture = None

        self.video_label.config(image="",
                                text="Camera Feed\n\nClick 'Start Live Camera' to begin")

    def _recognition_loop(self):
        self.capture = cv2.VideoCapture(0)
        if not self.capture.isOpened():
            self.root.after(0, lambda: messagebox.showerror("Error", "Cannot open webcam!"))
            self.root.after(0, self._stop_attendance)
            return

        self.root.after(0, lambda: self._log("Webcam opened!"))
        frame_count = 0

        while self.is_running:
            ret, frame = self.capture.read()
            if not ret:
                break

            frame_count += 1
            display = frame.copy()
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

            # Detect every 2nd frame for speed
            if frame_count % 2 == 0:
                detected = face_cascade.detectMultiScale(
                    gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
                )
                self.current_faces = []
                current_mode = self.mode_var.get()

                for (x, y, w, h) in detected:
                    face_roi = gray[y:y+h, x:x+w]
                    name, conf = self.trainer.predict(face_roi)

                    if name != "Unknown":
                        # Crop face region from colored frame with padding
                        pad = 15
                        fy1, fy2 = max(0, y-pad), min(frame.shape[0], y+h+pad)
                        fx1, fx2 = max(0, x-pad), min(frame.shape[1], x+w+pad)
                        face_bgr = frame[fy1:fy2, fx1:fx2].copy()

                        rec = self.logger.records_today.get(name, {})
                        c_in = rec.get("check_in", "")
                        c_out = rec.get("check_out", "")

                        if current_mode == "check_in":
                            if not c_in:
                                success, msg = self.logger.mark_check_in(name, frame=face_bgr)
                                if success:
                                    n = name
                                    self.root.after(0, lambda n=n: self._log(f"Check-In: {n}"))
                                    self.root.after(0, self._update_today_count)
                                    rec = self.logger.records_today.get(name, {})
                                    c_in = rec.get("check_in", "")

                        elif current_mode == "check_out":
                            if c_in and not c_out:
                                success, msg = self.logger.mark_check_out(name, frame=face_bgr)
                                if success:
                                    n = name
                                    self.root.after(0, lambda n=n: self._log(f"Check-Out: {n}"))
                                    self.root.after(0, self._update_today_count)
                                    rec = self.logger.records_today.get(name, {})
                                    c_out = rec.get("check_out", "")

                        color = (0, 255, 0)
                        if c_out:
                            status_tag = f" 🚪 [Out: {c_out}]"
                        elif c_in:
                            status_tag = f" ✓ [In: {c_in}]"
                        else:
                            status_tag = " ⚠️ [Not Checked-In]"
                            if current_mode == "check_out":
                                color = (0, 165, 255)

                        label = f"{name} ({conf}%){status_tag}"
                    else:
                        color = (0, 0, 255)
                        label = "Unknown"
                        face_bgr = None

                    self.current_faces.append((x, y, w, h, label, color, face_bgr))

            # Draw boxes
            for face_tuple in self.current_faces:
                x, y, w, h, label, color = face_tuple[:6]
                cv2.rectangle(display, (x, y), (x+w, y+h), color, 2)
                cv2.rectangle(display, (x, y+h), (x+w, y+h+30), color, cv2.FILLED)
                cv2.putText(display, label, (x+5, y+h+22),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)

            # Show in Tkinter
            rgb = cv2.cvtColor(display, cv2.COLOR_BGR2RGB)
            img = Image.fromarray(rgb)

            lw = self.video_label.winfo_width()
            lh = self.video_label.winfo_height()
            if lw > 10 and lh > 10:
                img = img.resize((lw, lh), Image.LANCZOS)

            imgtk = ImageTk.PhotoImage(image=img)
            self.root.after(0, self._update_video, imgtk)

        if self.capture is not None:
            self.capture.release()
            self.capture = None

    def _update_video(self, imgtk):
        self.video_label.imgtk = imgtk
        self.video_label.config(image=imgtk, text="")

    def _update_today_count(self):
        self.today_label.config(text=f"Records today: {len(self.logger.records_today)}")

    def _add_new_face(self):
        name = simpledialog.askstring("Add New Face",
                                      "Enter the person's name:",
                                      parent=self.root)
        if not name or not name.strip():
            return

        name = name.strip()
        person_dir = os.path.join(FACES_DIR, name)
        os.makedirs(person_dir, exist_ok=True)

        self._log(f"Capturing faces for '{name}'...")
        self._set_status("Capturing...", "#6c5ce7")

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            messagebox.showerror("Error", "Cannot open webcam!")
            return

        messagebox.showinfo("Capture Faces",
                            f"Camera will open for '{name}'.\n\n"
                            f"Press SPACE to capture a photo (take 5-10 photos).\n"
                            f"Press ESC when done.")

        count = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            faces_detected = face_cascade.detectMultiScale(
                gray, scaleFactor=1.2, minNeighbors=5, minSize=(80, 80)
            )

            disp = frame.copy()
            for (x, y, w, h) in faces_detected:
                cv2.rectangle(disp, (x, y), (x+w, y+h), (0, 255, 0), 2)

            cv2.putText(disp, f"Capturing: {name}  |  Photos: {count}",
                        (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            cv2.putText(disp, "SPACE = Capture | ESC = Done",
                        (10, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
            cv2.imshow("Capture Face", disp)

            key = cv2.waitKey(1) & 0xFF
            if key == 32:  # SPACE
                if len(faces_detected) > 0:
                    count += 1
                    fname = f"{name}_{count}.jpg"
                    cv2.imwrite(os.path.join(person_dir, fname), frame)
                    self._log(f"  Captured photo {count}")
                else:
                    self._log("  No face detected, try again")
            elif key == 27:  # ESC
                break

        cap.release()
        cv2.destroyAllWindows()

        if count > 0:
            self._log(f"Saved {count} photos for '{name}'. Training...")
            self._reload_and_train()
            messagebox.showinfo("Success",
                                f"Added {count} photos for '{name}'!\n"
                                f"Face model retrained.")
        else:
            self._log("No photos captured.")
            self._set_status("Ready", "#00b894")

    def _view_attendance(self):
        records = self.logger.get_today_records()

        popup = tk.Toplevel(self.root)
        popup.title("Today's Attendance & Face Snapshots")
        popup.geometry("750x450")
        popup.configure(bg="#1a1a2e")
        popup.transient(self.root)

        tk.Label(popup,
                 text=f"Attendance Log - {datetime.now().strftime('%B %d, %Y')}",
                 font=("Segoe UI", 14, "bold"), fg="#e94560",
                 bg="#1a1a2e", pady=8).pack(fill=tk.X)

        if not records:
            tk.Label(popup, text="No attendance recorded today.",
                     font=("Segoe UI", 12), fg="#a0a0b0",
                     bg="#1a1a2e", pady=50).pack()
            return

        main_frame = tk.Frame(popup, bg="#1a1a2e")
        main_frame.pack(fill=tk.BOTH, expand=True, padx=15, pady=5)

        # Left Treeview
        tf = tk.Frame(main_frame, bg="#1a1a2e")
        tf.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        style = ttk.Style()
        style.theme_use("default")
        style.configure("Att.Treeview", background="#0f3460",
                        foreground="#dfe6e9", fieldbackground="#0f3460",
                        font=("Segoe UI", 10), rowheight=28)
        style.configure("Att.Treeview.Heading", background="#16213e",
                        foreground="#e94560", font=("Segoe UI", 10, "bold"))

        tree = ttk.Treeview(tf, columns=("Name", "Date", "CheckIn", "CheckOut", "Status"),
                            show="headings", style="Att.Treeview")
        tree.heading("Name", text="Name")
        tree.heading("Date", text="Date")
        tree.heading("CheckIn", text="Check-In")
        tree.heading("CheckOut", text="Check-Out")
        tree.heading("Status", text="Status")

        tree.column("Name", width=120)
        tree.column("Date", width=90)
        tree.column("CheckIn", width=80)
        tree.column("CheckOut", width=80)
        tree.column("Status", width=90)
        tree.pack(fill=tk.BOTH, expand=True)

        # Right photo preview frame
        rf = tk.LabelFrame(main_frame, text=" Face Photo Snapshot ",
                           font=("Segoe UI", 10, "bold"), fg="#e94560",
                           bg="#0f3460", padx=10, pady=10)
        rf.pack(side=tk.RIGHT, fill=tk.Y, padx=(5, 0))

        photo_label = tk.Label(rf, text="Click a record to view\nface photo snapshot",
                               font=("Segoe UI", 9), fg="#a0a0b0", bg="#0f3460",
                               width=22, height=10)
        photo_label.pack(fill=tk.BOTH, expand=True)

        for r in records:
            tree.insert("", tk.END, values=(r[0], r[1], r[2], r[3], r[4]))

        def on_select(event):
            selected = tree.selection()
            if not selected:
                return
            vals = tree.item(selected[0], "values")
            name = vals[0]
            rec = self.logger.records_today.get(name, {})
            snap_path = rec.get("snapshot", "")

            if snap_path and os.path.exists(snap_path):
                try:
                    img = Image.open(snap_path)
                    img = img.resize((180, 180), Image.LANCZOS)
                    imgtk = ImageTk.PhotoImage(img)
                    photo_label.config(image=imgtk, text="")
                    photo_label.imgtk = imgtk
                except Exception as e:
                    photo_label.config(image="", text=f"Error loading photo:\n{e}")
            else:
                photo_label.config(image="", text=f"No Photo Snapshot\nrecorded for {name}")

        tree.bind("<<TreeviewSelect>>", on_select)

        children = tree.get_children()
        if children:
            tree.selection_set(children[0])
            on_select(None)

        tk.Label(popup, text=f"Total Today: {len(records)} record(s)",
                 font=("Segoe UI", 10, "bold"), fg="#00b894",
                 bg="#1a1a2e", pady=6).pack(fill=tk.X)

    def _on_close(self):
        self.is_running = False
        if self.capture is not None:
            self.capture.release()
        self.root.destroy()


# ──────────────────────────────────────────────
# ENTRY POINT
# ──────────────────────────────────────────────
if __name__ == "__main__":
    print("=" * 50)
    print("  Face Recognition Attendance System")
    print("=" * 50)
    root = tk.Tk()
    app = AttendanceApp(root)
    root.mainloop()
