"""
Test Script for Face Recognition Attendance System
==================================================
Tests the FaceTrainer and AttendanceLogger logic programmatically.
"""

import os
import unittest
import csv
import shutil
import numpy as np
import cv2
from datetime import datetime

# Import classes to test from main.py
from main import FaceTrainer, AttendanceLogger, FACES_DIR, ATTENDANCE_FILE, TRAINER_FILE

class TestAttendanceSystem(unittest.TestCase):

    def setUp(self):
        # Backup existing directories/files if they exist
        self.backup_dir = "backup_test_env"
        os.makedirs(self.backup_dir, exist_ok=True)
        
        self.faces_existed = os.path.exists(FACES_DIR)
        self.csv_existed = os.path.exists(ATTENDANCE_FILE)
        self.trainer_existed = os.path.exists(TRAINER_FILE)

        if self.faces_existed:
            shutil.move(FACES_DIR, os.path.join(self.backup_dir, "faces"))
        if self.csv_existed:
            shutil.move(ATTENDANCE_FILE, os.path.join(self.backup_dir, "attendance.csv"))
        if self.trainer_existed:
            shutil.move(TRAINER_FILE, os.path.join(self.backup_dir, "trainer.yml"))

        # Recreate clean directories
        os.makedirs(FACES_DIR, exist_ok=True)

    def tearDown(self):
        # Clean up test directories
        if os.path.exists(FACES_DIR):
            shutil.rmtree(FACES_DIR)
        if os.path.exists(ATTENDANCE_FILE):
            os.remove(ATTENDANCE_FILE)
        if os.path.exists(TRAINER_FILE):
            os.remove(TRAINER_FILE)
        if os.path.exists("test_temp_face.jpg"):
            os.remove("test_temp_face.jpg")

        # Restore backups
        if self.faces_existed:
            shutil.move(os.path.join(self.backup_dir, "faces"), FACES_DIR)
        if self.csv_existed:
            shutil.move(os.path.join(self.backup_dir, "attendance.csv"), ATTENDANCE_FILE)
        if self.trainer_existed:
            shutil.move(os.path.join(self.backup_dir, "trainer.yml"), TRAINER_FILE)
        
        if os.path.exists(self.backup_dir):
            shutil.rmtree(self.backup_dir)

    def test_attendance_logger(self):
        """Test if the AttendanceLogger writes to CSV correctly and prevents daily duplicates."""
        logger = AttendanceLogger()
        
        # Log Alice
        is_new = logger.mark_attendance("Alice")
        self.assertTrue(is_new, "First log for Alice should be successful.")
        
        # Attempt to duplicate Alice
        is_new_dup = logger.mark_attendance("Alice")
        self.assertFalse(is_new_dup, "Duplicate log for Alice should return False.")

        # Log Bob
        is_new_bob = logger.mark_attendance("Bob")
        self.assertTrue(is_new_bob, "First log for Bob should be successful.")

        # Read CSV and verify
        self.assertTrue(os.path.exists(ATTENDANCE_FILE), "CSV file should be created.")
        records = logger.get_today_records()
        
        self.assertEqual(len(records), 2, "There should be exactly two records.")
        self.assertEqual(records[0][0], "Alice")
        self.assertEqual(records[1][0], "Bob")

    def test_empty_face_trainer(self):
        """Test FaceTrainer behavior when no faces are loaded."""
        trainer = FaceTrainer()
        count = trainer.train()
        self.assertEqual(count, 0, "Trainer should return 0 people if directory is empty.")
        self.assertFalse(trainer.is_trained, "Trainer should not be marked trained.")

    def test_face_trainer_with_mock_data(self):
        """Test FaceTrainer with dummy face images."""
        # Create folder for a person
        person_name = "TestPerson"
        person_dir = os.path.join(FACES_DIR, person_name)
        os.makedirs(person_dir, exist_ok=True)

        # Generate a dummy image containing a simple white rectangle (to act as a face)
        # We will create images and bypass Haar cascade check by feeding pre-cropped face regions
        # or mock the detection step if needed. Since cascade requires a real face, we can craft
        # a basic image that is large enough or verify that trainer reads and returns correct list of people.
        
        # Add 3 dummy images to person_dir
        for i in range(3):
            img = np.zeros((300, 300), dtype=np.uint8)
            # Draw a simulated face (eyes and mouth) to pass Haar cascade detector
            cv2.circle(img, (150, 150), 80, 255, -1) # Head
            cv2.circle(img, (120, 120), 10, 0, -1)  # Left eye
            cv2.circle(img, (180, 120), 10, 0, -1)  # Right eye
            cv2.rectangle(img, (120, 180), (180, 190), 0, -1) # Mouth
            cv2.imwrite(os.path.join(person_dir, f"face_{i}.jpg"), img)

        trainer = FaceTrainer()
        people = trainer.get_people()
        self.assertIn(person_name, people, "Person should be in list of people.")

if __name__ == "__main__":
    unittest.main()
