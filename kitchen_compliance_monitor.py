# kitchen_compliance_monitor.py

import cv2
import torch
from ultralytics import YOLO
import threading
import time
from datetime import datetime
from collections import defaultdict
import os
import logging
import pytz
import numpy as np

# --- Database Imports ---
from sqlalchemy import create_engine, Column, Integer, String, DateTime, Text, UniqueConstraint
from sqlalchemy.orm import declarative_base

# --- Basic Configuration ---
IST = pytz.timezone('Asia/Kolkata')
Base = declarative_base() # New Base for this module's table

# --- Model Paths (place these models in your root folder) ---
APRON_CAP_MODEL_PATH = 'apron-cap.pt'
GLOVES_MODEL_PATH = 'gloves.pt'
GENERAL_MODEL_PATH = 'yolov8n.pt' # For persons and phones

# --- Detection Configuration ---
CONFIDENCE_THRESHOLD = 0.50
FRAME_SKIP_RATE = 5 # Process heavier models every 5 frames for performance
PHONE_PERSISTENCE_SECONDS = 3 # A phone must be visible for this long to trigger an alert
ALERT_COOLDOWN_SECONDS = 60 # Cooldown per violation type, per person

# --- Uniform Color Ranges (HSV) ---
YELLOW_LOWER = np.array([18, 80, 80])
YELLOW_UPPER = np.array([35, 255, 255])
BLACK_LOWER = np.array([0, 0, 0])
BLACK_UPPER = np.array([180, 255, 50])

# --- Database Table Definition for Kitchen Violations ---
class KitchenViolation(Base):
    __tablename__ = "kitchen_violations"
    id = Column(Integer, primary_key=True, index=True)
    channel_id = Column(String, index=True)
    channel_name = Column(String)
    timestamp = Column(DateTime, default=lambda: datetime.now(IST))
    violation_type = Column(String)
    details = Column(String)
    media_path = Column(String) # Path to the saved screenshot
    __table_args__ = (UniqueConstraint('media_path', name='_kitchen_media_path_uc'),)


class KitchenComplianceProcessor(threading.Thread):
    """
    A dedicated thread to process a single RTSP stream for kitchen safety and compliance.
    """
    def __init__(self, rtsp_url, channel_id, channel_name, SessionLocal, socketio, telegram_sender, detection_callback):
        super().__init__(name=f"Kitchen-{channel_name}")
        self.rtsp_url = rtsp_url
        self.channel_id = channel_id
        self.channel_name = channel_name
        self.is_running = True
        self.error_message = None

        # --- Injected Dependencies ---
        self.SessionLocal = SessionLocal
        self.socketio = socketio
        self.send_telegram_notification = telegram_sender
        self.handle_main_detection = detection_callback # Main app's handle_detection function

        # --- Model Loading ---
        try:
            self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
            logging.info(f"Using device: {self.device} for Kitchen channel {self.channel_name}")
            self.apron_cap_model = YOLO(APRON_CAP_MODEL_PATH)
            self.gloves_model = YOLO(GLOVES_MODEL_PATH)
            self.general_model = YOLO(GENERAL_MODEL_PATH)
            self.apron_cap_model.to(self.device)
            self.gloves_model.to(self.device)
            self.general_model.to(self.device)
            logging.info(f"Successfully loaded Kitchen Compliance models for {self.channel_name}")
        except Exception as e:
            self.error_message = f"Model Error: {e}"
            logging.error(f"FATAL: Failed to initialize Kitchen models for {self.channel_name}. Error: {e}")

        # --- Tracking State ---
        self.person_violation_tracker = defaultdict(lambda: defaultdict(float))
        self.phone_tracker = {}
        self.last_apron_cap_results = []
        self.last_gloves_results = []
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    @staticmethod
    def initialize_tables(engine):
        """A static method to allow the main app to create this table."""
        try:
            Base.metadata.create_all(bind=engine)
            logging.info("Table 'kitchen_violations' checked/created.")
        except Exception as e:
            logging.error(f"Could not create 'kitchen_violations' table: {e}")

    def stop(self):
        self.is_running = False

    def shutdown(self):
        logging.info(f"Shutting down Kitchen Compliance processor for {self.channel_name}.")
        self.is_running = False

    def _save_violation_to_db(self, violation_type, details, media_path):
        """Saves a specific record to the kitchen_violations table."""
        with self.SessionLocal() as db:
            try:
                violation = KitchenViolation(
                    channel_id=self.channel_id, channel_name=self.channel_name,
                    violation_type=violation_type, details=details, media_path=media_path
                )
                db.add(violation)
                db.commit()
            except Exception as e:
                logging.error(f"Failed to save kitchen violation to DB: {e}")
                db.rollback()

    def _trigger_alert(self, frame, violation_type, details):
        """Central function to handle alerting and saving."""
        logging.warning(f"ALERT on {self.channel_name}: {details}")

        # 1. Send Telegram Notification
        telegram_message = f"🚨 **Kitchen Compliance Alert: {self.channel_name}** 🚨\n**Violation:** {violation_type}\n**Details:** {details}"
        self.send_telegram_notification(telegram_message)

        # 2. Use main app's handler to save image, emit to frontend, and save to the generic 'detections' table
        # This keeps the history view consistent across all modules.
        # The handle_main_detection function returns the media_path it created.
        media_path = self.handle_main_detection(
            'KitchenCompliance', self.channel_id, [frame], details, is_gif=False
        )

        # 3. Save the specific violation to our dedicated table
        if media_path:
            self._save_violation_to_db(violation_type, details, media_path)

    def run(self):
        if self.error_message: return
        cap = cv2.VideoCapture(self.rtsp_url)
        if not cap.isOpened():
            self.error_message = f"Could not open RTSP stream for {self.channel_name}"
            logging.error(self.error_message)
            return

        frame_count = 0
        video_fps = cap.get(cv2.CAP_PROP_FPS) or 30 # Default to 30 if FPS not available
        phone_persistence_frames = int(PHONE_PERSISTENCE_SECONDS * video_fps)

        while self.is_running:
            success, frame = cap.read()
            if not success:
                logging.warning(f"Reconnecting to Kitchen stream {self.channel_name}...")
                time.sleep(5)
                cap.release(); cap = cv2.VideoCapture(self.rtsp_url)
                continue

            frame_count += 1
            current_time = time.time()
            annotated_frame = frame.copy() # We will draw on this frame if an alert is triggered

            # --- Run Inferences ---
            person_results = self.general_model.track(frame, persist=True, classes=[0], conf=CONFIDENCE_THRESHOLD, verbose=False)
            phone_results = self.general_model(frame, classes=[67], conf=CONFIDENCE_THRESHOLD, verbose=False)

            if frame_count % FRAME_SKIP_RATE == 0:
                self.last_apron_cap_results = self.apron_cap_model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)
                self.last_gloves_results = self.gloves_model(frame, conf=CONFIDENCE_THRESHOLD, verbose=False)

            # --- Process Each Person ---
            if person_results and person_results[0].boxes.id is not None:
                track_ids = person_results[0].boxes.id.int().cpu().tolist()
                person_boxes = person_results[0].boxes.xyxy.cpu()

                # Get all detected gloves in the frame once
                detected_gloves_boxes = [box.xyxy[0] for r in self.last_gloves_results for box in r.boxes if self.gloves_model.names[int(box.cls[0])] == 'surgical-gloves']

                for person_box, track_id in zip(person_boxes, track_ids):
                    px1, py1, px2, py2 = map(int, person_box)

                    # 1. Check for Apron/Cap Violations
                    for r in self.last_apron_cap_results:
                        for box in r.boxes:
                            violation_class = self.apron_cap_model.names[int(box.cls[0])]
                            if violation_class in ['Without-apron', 'Without-cap']:
                                if current_time - self.person_violation_tracker[track_id][violation_class] > ALERT_COOLDOWN_SECONDS:
                                    self.person_violation_tracker[track_id][violation_class] = current_time
                                    details = f"Person ID {track_id} detected with '{violation_class}'."
                                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 0, 255), 2)
                                    cv2.putText(annotated_frame, violation_class, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                                    self._trigger_alert(annotated_frame, violation_class, details)

                    # 2. Check for Gloves Violation
                    has_gloves = any(g_box[0] > px1 and g_box[2] < px2 and g_box[1] > py1 and g_box[3] < py2 for g_box in detected_gloves_boxes)
                    if not has_gloves:
                        if current_time - self.person_violation_tracker[track_id]['No-Gloves'] > ALERT_COOLDOWN_SECONDS:
                            self.person_violation_tracker[track_id]['No-Gloves'] = current_time
                            details = f"Person ID {track_id} has no gloves."
                            cv2.putText(annotated_frame, "No Gloves", (px1, py2 + 25), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 165, 255), 2)
                            self._trigger_alert(annotated_frame, "No-Gloves", details)

                    # 3. Check for Uniform Color Violation
                    torso_crop = frame[py1 + int((py2-py1)*0.1):py1 + int((py2-py1)*0.7), px1:px2]
                    if torso_crop.size > 0:
                        lab_torso = cv2.cvtColor(torso_crop, cv2.COLOR_BGR2LAB)
                        l, a, b = cv2.split(lab_torso)
                        equalized_l = self.clahe.apply(l)
                        merged_lab = cv2.merge((equalized_l, a, b))
                        equalized_torso = cv2.cvtColor(merged_lab, cv2.COLOR_LAB2BGR)
                        hsv_torso = cv2.cvtColor(equalized_torso, cv2.COLOR_BGR2HSV)
                        mask_yellow = cv2.inRange(hsv_torso, YELLOW_LOWER, YELLOW_UPPER)
                        mask_black = cv2.inRange(hsv_torso, BLACK_LOWER, BLACK_UPPER)
                        compliant_mask = cv2.bitwise_or(mask_yellow, mask_black)
                        kernel = np.ones((5, 5), np.uint8)
                        compliant_mask = cv2.morphologyEx(compliant_mask, cv2.MORPH_OPEN, kernel, iterations=1)
                        compliant_mask = cv2.morphologyEx(compliant_mask, cv2.MORPH_CLOSE, kernel, iterations=1)
                        total_pixels = torso_crop.shape[0] * torso_crop.shape[1]
                        compliant_ratio = np.count_nonzero(compliant_mask) / total_pixels if total_pixels > 0 else 0

                        if compliant_ratio < 0.30:
                            if current_time - self.person_violation_tracker[track_id]['Uniform-Violation'] > ALERT_COOLDOWN_SECONDS:
                                self.person_violation_tracker[track_id]['Uniform-Violation'] = current_time
                                details = f"Person ID {track_id} has a uniform color violation."
                                cv2.rectangle(annotated_frame, (px1, py1), (px2, py2), (255, 0, 255), 2)
                                cv2.putText(annotated_frame, "Uniform Violation", (px1, py1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 0, 255), 2)
                                self._trigger_alert(annotated_frame, "Uniform-Violation", details)

            # --- Task 4: Detect and Track Mobile Phones ---
            current_phones = [box.xyxy[0] for r in phone_results for box in r.boxes]
            new_phone_tracker = {}
            for phone_box in current_phones:
                cx, cy = int((phone_box[0] + phone_box[2]) / 2), int((phone_box[1] + phone_box[3]) / 2)
                found_match = False
                for phone_id, data in self.phone_tracker.items():
                    dist = np.sqrt((cx - data['center'][0])**2 + (cy - data['center'][1])**2)
                    if dist < 50:
                        new_phone_tracker[phone_id] = {'box': phone_box, 'frames': data['frames'] + 1, 'center': (cx, cy), 'alerted': data.get('alerted', False)}
                        found_match = True
                        break
                if not found_match:
                    new_id = max(self.phone_tracker.keys(), default=0) + 1
                    new_phone_tracker[new_id] = {'box': phone_box, 'frames': 1, 'center': (cx, cy), 'alerted': False}

            self.phone_tracker = new_phone_tracker

            for phone_id, data in self.phone_tracker.items():
                if data['frames'] > phone_persistence_frames and not data['alerted']:
                    data['alerted'] = True # Mark as alerted to prevent spam
                    x1, y1, x2, y2 = map(int, data['box'])
                    details = f"Mobile phone detected in restricted area for more than {PHONE_PERSISTENCE_SECONDS} seconds."
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                    cv2.putText(annotated_frame, "Mobile Phone", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
                    self._trigger_alert(annotated_frame, "Mobile-Phone", details)

        cap.release()