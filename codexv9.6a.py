#!/usr/bin/env python3
"""
yolo_qa_gui.py — YOLO GUI with Gas Cooker QA Logic and Barcode Reader
    - Barcode reader integration with HID support
    - FIFO Queue system for assembly line tracking
    - Image saving with barcode names
    - Excel export functionality
    - Verification system for assembly lines.
"""
import os
import sys
import threading
import time
import json
import csv
from collections import Counter, deque
from queue import Queue, Empty
from datetime import datetime
import tkinter as tk
from tkinter import filedialog, messagebox, simpledialog, ttk
from datetime import datetime
import traceback

import cv2
import numpy as np
from PIL import Image, ImageTk
from inference_backend import InferenceBackend
from sound_manager import SoundManager

# Try to import keyboard for barcode detection
try:
    import keyboard
    KEYBOARD_AVAILABLE = True
except ImportError:
    KEYBOARD_AVAILABLE = False
    print("Note: 'keyboard' module not installed. Using tkinter key events instead.")

# Try to import pandas for Excel export
try:
    import pandas as pd
    PANDAS_AVAILABLE = True
except ImportError:
    PANDAS_AVAILABLE = False
    print("Note: 'pandas' module not installed. Using CSV export instead.")

# Excel writer support
try:
    from openpyxl import Workbook, load_workbook
    OPENPYXL_AVAILABLE = True
except ImportError:
    OPENPYXL_AVAILABLE = False
    print("Note: 'openpyxl' module not installed. Excel persistence disabled.")

# Pillow resampling compatibility
try:
    RESAMPLE = Image.Resampling.LANCZOS
except AttributeError:
    RESAMPLE = getattr(Image, "LANCZOS", Image.BICUBIC)

# ultralytics YOLO
try:
    from ultralytics import YOLO
except Exception:
    YOLO = None

# Device auto-detect
try:
    import torch
    CUDA_AVAILABLE = torch.cuda.is_available()
    CUDA_DEVICE_NAME = torch.cuda.get_device_name(0) if CUDA_AVAILABLE else ""
except Exception:
    CUDA_AVAILABLE = False
    CUDA_DEVICE_NAME = ""



MODEL_FILENAME = "yolo11m-v2.pt"
OUTPUT_DIR = os.path.join(os.getcwd(), "results")
MODELS_JSON_FILE = "cooker_models.json"
BARCODES_JSON_FILE = "scanned_barcodes.json"
EXCEL_FILE = "assembly_line_log.xlsx"
CSV_FILE = "assembly_line_log.csv"
ROI_SETTINGS_FILE = "roi_settings.json"
TIMING_SETTINGS_FILE = "timing_settings.json"
MODEL_LOOKUP_FILE = "list_model_lookup.xlsx"
os.makedirs(OUTPUT_DIR, exist_ok=True)
QUEUE_MAX_DEFAULT = 2000
EXCEL_HEADERS = [
    "Barcode",
    "Timestamp",
    "Status",
    "QA_Result",
    "Processed_Time",
    "Image_Saved"
]

# The specific labels defined by the user
PART_LABELS = [
    "Coffee_cast",
    "middle_grate",
    "side_grate",
    "Rise_cast",
    "Fork_support",
    "Chicken_Roasting_Fork",
    "HP_Cleaner_Bottle",
    "Cooker_Legs"
]

PART_LOCALIZATION = {
    "Coffee_cast": {"en": "coffee cast", "fa": "پایه قهوه جوش"},
    "middle_grate": {"en": "middle grate", "fa": "شبکه میانی"},
    "side_grate": {"en": "side grate", "fa": "شبکه کناری"},
    "Rise_cast": {"en": "rise cast", "fa": "پایه پلوپز"},
    "Fork_support": {"en": "fork support", "fa": "پایه نگهدارنده سیخ"},
    "Chicken_Roasting_Fork": {"en": "rotasry chicken fork", "fa": "سیخ جوجه گردان"},
    "HP_Cleaner_Bottle": {"en": "cleaner liquid bottle", "fa": "بطری تمیز کننده"},
    "Cooker_Legs": {"en": "cooker legs", "fa": "پایه اجاق گاز"},
}

UI_TEXTS = {
    "en": {
        "title": "Gas Cooker QA — Vision System with Barcode Reader",
        "language": "Language:",
        "queue": "📦 Barcode Scanner Queue (FIFO)",
        "manual_entry": "Manual Entry:",
        "missing_parts_title": "⚠ Missing / Extra Parts",
        "missing_parts_none": "None",
        "enable_scanner": "Enable Scanner",
        "select_active_model": "Select Active Model:",
        "edit_create_models": "Edit / Create Models",
        "timing_settings": "Timing Settings",
        "roi_settings": "ROI Settings",
        "waiting_for_next": "Waiting for next product to enter",
        "conf": "Conf:",
        "size": "Size:",
        "skip": "Skip:",
        "backend": "Backend:",
        # button texts
        "load_yolo": "Load YOLO",
        "browse": "Browse...",
        "load_model_roi": "Load Model ROI",
        "save_roi_to_model": "Save ROI to Model",
        "start_cam": "Start Cam",
        "stop_cam": "Stop Cam",
        "img_mode": "Img Mode",
        "prev": "<< Prev",
        "next": "Next >>",
        "save_snapshot": "Save Snapshot",
        "reset_line": "Reset Line",
        "export_data": "Export Data",
        "clear_queue": "Clear Queue",
        "remove_processed": "Remove Processed",
        "reinspect_selected": "Re-inspect Selected",
        "delete_selected_row": "Delete Selected Row",
        "add": "Add",
        "qa_spec_manager": "QA Specification Manager",
        "roi_title": "ROI + Trigger Settings",
        "enable_roi_video": "Enable ROI (Video Mode)",
        "x_label": "X:",
        "y_label": "Y:",
        "width_label": "Width:",
        "height_label": "Height:",
        "trigger_gate": "Trigger gate (inside ROI)",
        "trigger_strip_width": "Trigger strip width (px):",
        "left": "Left",
        "right": "Right",
        "up": "Up",
        "down": "Down",
        "motion_threshold_pixels": "Motion threshold (pixels):",
        "motion_threshold_percent": "Motion threshold (% area):",
        "required_motion_frames": "Required motion frames:",
        "trigger_cooldown": "Trigger cooldown (s):",
        "use_full_frame": "Use Full Frame",
    },
    "fa": {
        "title": "کنترل کیفیت اجاق گاز — بینایی ماشین با بارکدخوان",
        "language": "زبان:",
        "queue": "📦 صف بارکد اسکنر (FIFO)",
        "manual_entry": "ورود دستی:",
        "missing_parts_title": "⚠ کمبود / اضافات قطعات",
        "missing_parts_none": "ندارد",
        "enable_scanner": "فعال‌سازی اسکنر",
        "select_active_model": "انتخاب مدل فعال:",
        "edit_create_models": "ویرایش / ساخت مدل",
        "timing_settings": "تنظیمات زمان‌بندی",
        "roi_settings": "تنظیمات ROI",
        "waiting_for_next": "در انتظار ورود محصول بعدی",
        "conf": "محدوده اطمینان:",
        "size": "اندازه:",
        "skip": "پرش:",
        "backend": "پردازنده:",
        # button texts
        "load_yolo": "بارگذاری YOLO",
        "browse": "مرور...",
        "load_model_roi": "بارگذاری ROI مدل",
        "save_roi_to_model": "ذخیره ROI در مدل",
        "start_cam": "شروع دوربین",
        "stop_cam": "توقف دوربین",
        "img_mode": "حالت تصویر",
        "prev": "<< قبلی",
        "next": "بعدی >>",
        "save_snapshot": "ذخیره عکس",
        "reset_line": "بازنشانی خط",
        "export_data": "خروجی داده",
        "clear_queue": "پاک‌کردن صف",
        "remove_processed": "حذف پردازش‌شده‌ها",
        "reinspect_selected": "بازرسی مجدد ردیف",
        "delete_selected_row": "حذف سطر انتخاب‌شده",
        "add": "افزودن",
        "qa_spec_manager": "مدیریت مشخصات QA",
        "roi_title": "تنظیمات ROI و تریگر",
        "enable_roi_video": "فعال‌سازی ROI (حالت ویدئو)",
        "x_label": "X:",
        "y_label": "Y:",
        "width_label": "عرض:",
        "height_label": "ارتفاع:",
        "trigger_gate": "دروازه تریگر (داخل ROI)",
        "trigger_strip_width": "عرض نوار تریگر (px):",
        "left": "چپ",
        "right": "راست",
        "up": "بالا",
        "down": "پایین",
        "motion_threshold_pixels": "آستانه حرکت (پیکسل):",
        "motion_threshold_percent": "آستانه حرکت (% سطح):",
        "required_motion_frames": "فریم‌های موردنیاز حرکت:",
        "trigger_cooldown": "خنک‌سازی تریگر (ثانیه):",
        "use_full_frame": "استفاده از کل فریم",
    },
}

class BarcodeQueue:
    """Manages the FIFO barcode queue for assembly line tracking"""
    def __init__(self, max_size=QUEUE_MAX_DEFAULT):
        self.max_size = int(max_size)
        self.queue = deque(maxlen=self.max_size)  # Oldest at index 0
        self.current_processing = None  # Currently processing barcode
        self.scan_history = []
        self.scan_lock = threading.Lock()
        self.scan_buffer = ""
        self.scanning = False
        self.last_scan_time = 0
        self.barcode_enter_delay = 0.1

        
            
    def add_barcode(self, barcode, model_name=None):
        """Add a barcode to the end of FIFO queue (no duplicates)"""
        with self.scan_lock:
            # Check if barcode already exists in queue (pending or processed)
            for item in self.queue:
                if item["barcode"] == barcode:
                    print(f"[BARCODE] Duplicate barcode rejected: {barcode}")
                    return None  # Return None to indicate duplicate
            
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            entry = {
                "barcode": barcode,
                "timestamp": timestamp,
                "status": "pending",
                "qa_result": None,
                "image_saved": False,
                "processed_time": None,
                "model_name": model_name or ""
            }
            self.queue.append(entry)  # Append to end (FIFO)
            print(f"[BARCODE] Added to queue: {barcode} at {timestamp} (Position: {len(self.queue)})")
            return entry
    
    def get_next_to_process(self):
        """Get the oldest pending barcode to process, prioritize current failed product"""
        with self.scan_lock:
            # First, check for the currently processing barcode
            if self.current_processing:
                for item in self.queue:
                    if item["barcode"] == self.current_processing:
                        # Return this item if it's not already passed
                        if item.get("qa_result") != "PASS":
                            return item
            
            # Then get regular pending items (including failed ones that haven't passed)
            for item in self.queue:
                if item["status"] == "pending":
                    return item
            
            return None
        
    def mark_as_processing(self, barcode):
        """Mark a barcode as currently being processed"""
        with self.scan_lock:
            for item in self.queue:
                if item["barcode"] == barcode:
                    self.current_processing = barcode
                    return True
            return False
        
    def mark_as_processed(self, barcode, qa_result, image_saved=False):
        """Mark a barcode as processed with QA result"""
        with self.scan_lock:
            for item in self.queue:
                if item["barcode"] == barcode:
                    # CRITICAL FIX: Only mark as "processed" if PASSED
                    # Failed items stay with their current status (usually "pending")
                    if qa_result == "PASS":
                        item["status"] = "processed"
                        item["qa_result"] = "PASS"
                        item["image_saved"] = image_saved
                        item["processed_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        if self.current_processing == barcode:
                            self.current_processing = None
                        print(f"[DEBUG] Marked {barcode} as PASSED - status: processed")
                    elif qa_result == "FAIL":
                        # DO NOT change status to "processed" for failed items!
                        # Keep it as "pending" so it stays in queue for re-inspection
                        item["qa_result"] = "FAIL"
                        item["image_saved"] = image_saved
                        item["processed_time"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        # Don't clear current_processing for failed items
                        print(f"[DEBUG] Marked {barcode} as FAILED - status stays: {item['status']}")
                    break
    
    def get_queue(self):
        """Get current queue as list (oldest first)"""
        with self.scan_lock:
            return list(self.queue)

    def get_item(self, barcode):
        """Get a queue item by barcode."""
        with self.scan_lock:
            for item in self.queue:
                if item["barcode"] == barcode:
                    return dict(item)
        return None
    
    def clear_queue(self):
        """Clear the queue"""
        with self.scan_lock:
            self.queue.clear()
            self.current_processing = None

    def remove_barcode(self, barcode):
        """Remove a specific barcode entry from queue and return True when removed."""
        with self.scan_lock:
            for idx, item in enumerate(self.queue):
                if item["barcode"] == barcode:
                    del self.queue[idx]
                    if self.current_processing == barcode:
                        self.current_processing = None
                    return True
        return False
    
    def remove_processed(self):
        """Remove all processed items from queue (but NOT failed items)"""
        with self.scan_lock:
            self.queue = deque([item for item in self.queue if item["status"] != "processed"], maxlen=self.max_size)

    def resize(self, new_size):
        """Resize underlying deque to new max size while preserving existing items (oldest kept)."""
        try:
            new_size = int(new_size)
        except Exception:
            return False
        with self.scan_lock:
            items = list(self.queue)
            # Keep the most recent items that fit into new_size (deque keeps newest on the right)
            if len(items) > new_size:
                # If shrinking, keep the newest 'new_size' items
                items = items[-new_size:]
            self.max_size = new_size
            self.queue = deque(items, maxlen=self.max_size)
        return True
    
    def save_history(self, filename=BARCODES_JSON_FILE):
        """Save scan history to JSON file"""
        try:
            with open(filename, 'w') as f:
                json.dump(self.scan_history, f, indent=4, default=str)
        except Exception as e:
            print(f"Error saving barcode history: {e}")
    
    def get_statistics(self):
        """Get queue statistics"""
        with self.scan_lock:
            total = len(self.queue)
            pending = sum(1 for e in self.queue if e["status"] == "pending")
            failed = sum(1 for e in self.queue if e["status"] == "failed")  # NEW
            processing = 1 if self.current_processing else 0
            processed = sum(1 for e in self.queue if e["status"] == "processed")
            passed = sum(1 for e in self.queue if e["qa_result"] == "PASS")
            # failed_count = sum(1 for e in self.queue if e["qa_result"] == "FAIL")  # Keep for reference
            return {
                "total": total,
                "pending": pending,
                "failed": failed,  # NEW
                "processing": processing,
                "processed": processed,
                "passed": passed,
                "failed_total": sum(1 for e in self.queue if e["qa_result"] == "FAIL")
            }

class YOLOGUI:
    def __init__(self, root):
        self.root = root
        self.root.title(UI_TEXTS["en"]["title"])
        self.root.geometry("1300x900")
        self.in_image_mode = False  # False = camera mode, True = image mode
        
        # Configure grid weights for proper resizing
        self.root.grid_rowconfigure(0, weight=1)
        self.root.grid_columnconfigure(0, weight=1)

        base_dir = getattr(sys, "_MEIPASS", os.getcwd())
        self.model_path = os.path.join(base_dir, MODEL_FILENAME)
        self.model = None
        self.device = "cuda" if CUDA_AVAILABLE else "cpu"
        self.cuda_video_available = self._detect_cuda_video()
        self.backend_mode = tk.StringVar(value="cpu")
        self.inference_backend = InferenceBackend(self.backend_mode.get())
        self.device_label_text = self._build_device_label()

        # QA Data
        self.known_models = {}
        self.current_target_model_name = tk.StringVar(value="")
        self.load_qa_models()
        # ROI per-model settings
        self.roi_settings = {}
        self.load_roi_settings()

        # Barcode System
        self.barcode_queue = BarcodeQueue()
        self.barcode_mode = tk.BooleanVar(value=True)
        self.barcode_buffer = ""
        self.last_key_time = 0
        self.last_qa_result = None
        
        # one-slot queue for frames
        self.frame_queue = Queue(maxsize=1)
        self.worker_running = False
        self.cap = None

        # image browsing
        self.image_files = []
        self.img_index = 0
        self.current_annotated = None

        # UI state values
        self.conf_thres = tk.DoubleVar(value=0.55)
        self.frame_skip = tk.IntVar(value=1)
        self.imgsz = tk.IntVar(value=640)

        # performance / fps
        self.fps_var = tk.StringVar(value="FPS: 0.0")
        self.parts_status_var = tk.StringVar(value="")
        self.missing_parts_var = tk.StringVar(value="Missing Parts: None")
        self.status_var = tk.StringVar(value="Status: STANDBY")
        self.barcode_status_var = tk.StringVar(value="Barcode: Ready")
        self.queue_status_var = tk.StringVar(value="Queue: 0 items")

        self.language_var = tk.StringVar(value="fa")
        self.sound_manager = SoundManager(os.path.join(os.getcwd(), "sounds"))
        self.model_lookup_cache = {}
        self.load_model_lookup_cache()
        self._accepted_audio_products = set()
        self._rejected_audio_products = set()
        self._waiting_audio_key = None
        
        # Assembly Line State Machine
        self.assembly_state = "STANDBY"  # STANDBY, PROCESSING, PASS, FAIL, BLOCKED
        self.current_product_under_camera = None  # Which barcode is currently being inspected
        self.fail_lock = False  # When FAIL happens, lock processing until resolved
        #new patch
        self.last_product_seen_time = 0
        self.product_detection_threshold = tk.DoubleVar(value=2.0)  # Seconds to consider product has left
        self.product_exit_hold_time = tk.DoubleVar(value=1.5)  # Seconds to confirm product removal
        self.stable_result_time = tk.DoubleVar(value=2.0)  # Seconds of stable result before decision
        self.auto_reset_time = tk.DoubleVar(value=10.0)  # Seconds before auto-reset on FAIL
        self.required_consecutive_frames = 3  # Need X consecutive frames for stable result
        self.consecutive_pass_frames = 0
        self.consecutive_fail_frames = 0
        self.awaiting_product_exit = False
        self.awaiting_next_product_entry = False
        self.last_product_exit_time = 0
        self.load_timing_settings()

        # ROI settings (video mode only)
        self.roi_enabled = tk.BooleanVar(value=False)
        self.roi_x = tk.IntVar(value=0)
        self.roi_y = tk.IntVar(value=0)
        self.roi_w = tk.IntVar(value=640)
        self.roi_h = tk.IntVar(value=480)

        # Trigger gate settings (inside ROI)
        self.trigger_margin = tk.IntVar(value=30)
        self.trigger_left_enabled = tk.BooleanVar(value=True)
        self.trigger_right_enabled = tk.BooleanVar(value=False)
        self.trigger_up_enabled = tk.BooleanVar(value=False)
        self.trigger_down_enabled = tk.BooleanVar(value=False)
        self.trigger_motion_threshold_pixels = tk.IntVar(value=220)
        self.trigger_motion_threshold_percent = tk.DoubleVar(value=2.0)
        self.trigger_min_frames = tk.IntVar(value=2)
        self.trigger_cooldown_seconds = tk.DoubleVar(value=1.2)
        self.trigger_active = False
        self.trigger_armed_side = None
        self.trigger_active_until = 0.0
        self.last_trigger_time = 0.0
        self.trigger_motion_frames = 0
        self.prev_trigger_gray = None
        self.trigger_gate_required = False

        # Checkbox selection state for barcode queue rows
        self.barcode_checkbox_states = {}  # Dict to track which barcodes are checked
            

        # GUI message system (no pop-ups) - MUST BE BEFORE build_ui()
        self.gui_message_var = tk.StringVar(value="System ready")
        self.gui_message_type = "info"  # info, warning, error, success
        # Track when the user last manually scrolled the list to temporarily suppress auto-scroll
        self.user_scrolled_until = 0
        
        self.build_ui()

        # Bindings for barcode detection
        self.setup_barcode_listener()
        
        self.root.after(100, lambda: self.root.focus_force())
        self.root.after(30, self._poll_queue)
        self.root.after(1000, self.update_barcode_display)
        self.root.protocol("WM_DELETE_WINDOW", self.on_app_close)
        self.apply_language()

    def _refresh_backend(self):
        """Apply backend mode selection with NVIDIA auto-fallback."""
        selected = self.backend_mode.get()
        self.inference_backend = InferenceBackend(selected)
        if selected == "nvidia" and self.inference_backend.mode != "nvidia":
            self.backend_mode.set("cpu")
            self.show_gui_message("⚠️ NVIDIA backend unavailable. Falling back to CPU.", "warning")
        self.device = "cuda" if self.inference_backend.mode == "nvidia" else "cpu"
        self.device_label_text = self._build_device_label()
        if hasattr(self, "device_label"):
            self.device_label.config(text=self.device_label_text)
        # Keep loaded model usable after backend switch.
        if self.model is not None and YOLO is not None:
            try:
                self.model = self.inference_backend.load_model(YOLO, self.model_path)
            except Exception as e:
                self.show_gui_message(f"⚠️ Backend switch model reload failed: {str(e)[:40]}...", "warning")


    def localize_part(self, part_name):
        lang = self.language_var.get()
        return PART_LOCALIZATION.get(part_name, {}).get(lang, part_name)

    def localize_issue(self, issue_type, count, part_name):
        part_text = self.localize_part(part_name)
        if issue_type == "missing":
            return f"Missing {abs(count)} {part_text}" if self.language_var.get() == "en" else f"کمبود {abs(count)} {part_text}"
        return f"Extra {abs(count)} {part_text}" if self.language_var.get() == "en" else f"اضافه {abs(count)} {part_text}"

    def apply_language(self):
        lang = self.language_var.get()
        self.root.title(UI_TEXTS[lang]["title"])

        if hasattr(self, "language_label"):
            self.language_label.config(text=UI_TEXTS[lang]["language"])
        if hasattr(self, "barcode_panel"):
            self.barcode_panel.config(text=UI_TEXTS[lang]["queue"])
        if hasattr(self, "qa_frame"):
            self.qa_frame.config(text=UI_TEXTS[lang]["qa_spec_manager"])
        if hasattr(self, "manual_entry_label"):
            self.manual_entry_label.config(text=UI_TEXTS[lang]["manual_entry"])
        if hasattr(self, "missing_parts_frame"):
            self.missing_parts_frame.config(text=UI_TEXTS[lang]["missing_parts_title"])
        if hasattr(self, "scanner_check"):
            self.scanner_check.config(text=UI_TEXTS[lang]["enable_scanner"])
        if hasattr(self, "active_model_label"):
            self.active_model_label.config(text=UI_TEXTS[lang]["select_active_model"])
        if hasattr(self, "edit_models_btn"):
            self.edit_models_btn.config(text=UI_TEXTS[lang]["edit_create_models"])
        if hasattr(self, "roi_btn"):
            self.roi_btn.config(text=UI_TEXTS[lang]["roi_settings"])
        if hasattr(self, "timing_btn"):
            self.timing_btn.config(text=UI_TEXTS[lang]["timing_settings"])
        if hasattr(self, "conf_label"):
            self.conf_label.config(text=UI_TEXTS[lang]["conf"])
        if hasattr(self, "size_label"):
            self.size_label.config(text=UI_TEXTS[lang]["size"])
        if hasattr(self, "skip_label"):
            self.skip_label.config(text=UI_TEXTS[lang]["skip"])
        if hasattr(self, "backend_label"):
            self.backend_label.config(text=UI_TEXTS[lang]["backend"])
        # Update dynamically created buttons
        if hasattr(self, "load_model_btn"):
            self.load_model_btn.config(text=UI_TEXTS[lang]["load_yolo"])
        if hasattr(self, "browse_btn"):
            self.browse_btn.config(text=UI_TEXTS[lang]["browse"])
        if hasattr(self, "load_model_roi_btn"):
            self.load_model_roi_btn.config(text=UI_TEXTS[lang]["load_model_roi"])
        if hasattr(self, "save_roi_btn"):
            self.save_roi_btn.config(text=UI_TEXTS[lang]["save_roi_to_model"])
        if hasattr(self, "webcam_btn"):
            self.webcam_btn.config(text=UI_TEXTS[lang]["start_cam"])
        if hasattr(self, "stop_btn"):
            self.stop_btn.config(text=UI_TEXTS[lang]["stop_cam"])
        if hasattr(self, "pic_btn"):
            self.pic_btn.config(text=UI_TEXTS[lang]["img_mode"])
        if hasattr(self, "prev_btn"):
            self.prev_btn.config(text=UI_TEXTS[lang]["prev"])
        if hasattr(self, "next_btn"):
            self.next_btn.config(text=UI_TEXTS[lang]["next"])
        if hasattr(self, "save_btn"):
            self.save_btn.config(text=UI_TEXTS[lang]["save_snapshot"])
        if hasattr(self, "reset_line_btn"):
            self.reset_line_btn.config(text=UI_TEXTS[lang]["reset_line"])
        if hasattr(self, "export_data_btn"):
            self.export_data_btn.config(text=UI_TEXTS[lang]["export_data"])
        if hasattr(self, "clear_queue_btn"):
            self.clear_queue_btn.config(text=UI_TEXTS[lang]["clear_queue"])
        if hasattr(self, "remove_processed_btn"):
            self.remove_processed_btn.config(text=UI_TEXTS[lang]["remove_processed"])
        if hasattr(self, "reinspect_btn"):
            self.reinspect_btn.config(text=UI_TEXTS[lang]["reinspect_selected"])
        if hasattr(self, "delete_selected_btn"):
            self.delete_selected_btn.config(text=UI_TEXTS[lang]["delete_selected_row"])
        if hasattr(self, "add_btn"):
            self.add_btn.config(text=UI_TEXTS[lang]["add"])
        if hasattr(self, "barcode_tree"):
            if lang == "fa":
                self.barcode_tree.heading('Position', text='ردیف')
                self.barcode_tree.heading('Barcode', text='بارکد')
                self.barcode_tree.heading('Model', text='گروه محصول')
                self.barcode_tree.heading('Time', text='زمان')
                self.barcode_tree.heading('Status', text='وضعیت')
                self.barcode_tree.heading('Result', text='نتیجه')
            else:
                self.barcode_tree.heading('Position', text='#')
                self.barcode_tree.heading('Barcode', text='Barcode')
                self.barcode_tree.heading('Model', text='Model')
                self.barcode_tree.heading('Time', text='Time')
                self.barcode_tree.heading('Status', text='Status')
                self.barcode_tree.heading('Result', text='Result')

        self._set_missing_parts(self.parts_status_var.get())

    def _play_waiting_once(self, key):
        if self._waiting_audio_key != key:
            self.sound_manager.play_waiting()
            self._waiting_audio_key = key

    def _play_accept_once(self, barcode):
        if barcode and barcode not in self._accepted_audio_products:
            self.sound_manager.play_accept()
            self._accepted_audio_products.add(barcode)

    def _play_reject_once(self, barcode, parts):
        if barcode and barcode not in self._rejected_audio_products:
            self.sound_manager.play_reject(parts)
            self._rejected_audio_products.add(barcode)

    def setup_barcode_listener(self):
        """Setup barcode scanner listener"""
        if KEYBOARD_AVAILABLE:
            keyboard.on_press(self._barcode_key_handler)
            print("Using keyboard module for barcode detection")
        else:
            self.root.bind_all('<Key>', self._tk_barcode_key_handler)
            print("Using tkinter key events for barcode detection")

    def _detect_cuda_video(self):
        """Detect whether OpenCV CUDA video processing is available."""
        if not hasattr(cv2, "cuda"):
            return False
        try:
            return cv2.cuda.getCudaEnabledDeviceCount() > 0
        except Exception:
            return False

    def _build_device_label(self):
        """Build a device label string with detected hardware info."""
        label = self.inference_backend.describe()
        if self.device == "cuda" and CUDA_DEVICE_NAME:
            label += f" ({CUDA_DEVICE_NAME})"
        if self.cuda_video_available:
            label += " | CUDA Video"
        return label
    
    def _barcode_key_handler(self, event):
        """Handle barcode scanner input using keyboard module"""
        if not self.barcode_mode.get():
            return
        
        current_time = time.time()
        key = event.name
        
        # Ignore modifier keys
        if len(key) > 1 and key not in ['enter', 'return']:
            return
        
        # Check if this is likely barcode scanner input (fast typing)
        if current_time - self.last_key_time > 0.5:
            self.barcode_buffer = ""
        
        self.last_key_time = current_time
        
        if key in ['enter', 'return']:
            if self.barcode_buffer:
                barcode = self.barcode_buffer.strip()
                if barcode:
                    self.process_barcode_scan(barcode)
                self.barcode_buffer = ""
        else:
            self.barcode_buffer += key
    
    def _tk_barcode_key_handler(self, event):
        """Handle barcode scanner input using tkinter events"""
        if not self.barcode_mode.get():
            return
        
        # Don't capture if user is typing in an entry widget
        if isinstance(event.widget, (tk.Entry, tk.Spinbox, ttk.Combobox, tk.Text)):
            return
        
        current_time = time.time()
        key = event.char
        
        # Check if this is likely barcode scanner input (fast typing)
        if current_time - self.last_key_time > 0.5:
            self.barcode_buffer = ""
        
        self.last_key_time = current_time
        
        if event.keysym in ['Return', 'Enter']:
            if self.barcode_buffer:
                barcode = self.barcode_buffer.strip()
                if barcode:
                    self.process_barcode_scan(barcode)
                self.barcode_buffer = ""
        elif key and key.isprintable():
            self.barcode_buffer += key

    def process_barcode_scan(self, barcode):
        """Process a scanned barcode - allow scans even if line is blocked."""
        barcode = (barcode or "").strip()
        if not barcode:
            return

        if self.fail_lock:
            self.show_gui_message(
                "⚠️ Line blocked for current product inspection. "
                "Barcode queued for later processing.",
                "warning"
            )
            self.flash_message_background("#FFF8DC", 500)

        if any(item["barcode"] == barcode for item in self.barcode_queue.get_queue()):
            self.show_gui_message(f"⚠️ Barcode {barcode} already exists in queue!", "warning")
            self.flash_message_background("#FFF8DC", 300)
            return

        detected_model, code_prefix = self.resolve_model_from_barcode(barcode)
        self._set_active_model(detected_model, source=f"barcode:{code_prefix}")

        self.barcode_status_var.set(f"Scanned: {barcode} | Model: {detected_model}")
        entry = self.barcode_queue.add_barcode(barcode, model_name=detected_model)
        if entry:
            self.update_barcode_listbox()
            self.flash_barcode_feedback()
            self.show_gui_message(
                f"✅ Barcode {barcode} added (Model: {detected_model}, Pos: {len(self.barcode_queue.get_queue())})",
                "success"
            )
            print(f"Barcode added to queue: {barcode} -> model: {detected_model}")
            
    def _set_active_model(self, model_name, source="manual"):
        model_name = (model_name or "").strip()
        if not model_name:
            return

        combo_values = list(self.model_combo['values']) if hasattr(self, 'model_combo') else []
        if model_name not in combo_values and hasattr(self, 'model_combo'):
            self.model_combo['values'] = tuple(list(combo_values) + [model_name])

        self.current_target_model_name.set(model_name)
        if model_name in self.known_models:
            self.apply_model_roi(model_name)
            self.show_gui_message(f"ℹ️ Active model set to {model_name} ({source})", "info")
        else:
            self.show_gui_message(f"⚠️ Active model {model_name} not found in QA models ({source})", "warning")

    def load_model_lookup_cache(self):
        """Load barcode-prefix(8) -> model mapping once at startup."""
        self.model_lookup_cache = {}
        lookup_path = os.path.join(os.getcwd(), MODEL_LOOKUP_FILE)
        if not os.path.exists(lookup_path):
            print(f"[MODEL_LOOKUP] File not found: {lookup_path}. Falling back to manual model selection.")
            return

        try:
            if PANDAS_AVAILABLE:
                df = pd.read_excel(lookup_path, usecols=[0, 1], dtype=str)
                for _, row in df.iterrows():
                    code = str(row.iloc[0]).strip().upper()
                    model = str(row.iloc[1]).strip()
                    if code and model and code.lower() != 'nan' and model.lower() != 'nan':
                        self.model_lookup_cache[code[:8]] = model
            elif OPENPYXL_AVAILABLE:
                wb = load_workbook(lookup_path, data_only=True, read_only=True)
                ws = wb.active
                for row in ws.iter_rows(min_row=1, values_only=True):
                    if not row or len(row) < 2:
                        continue
                    code = str(row[0]).strip().upper() if row[0] is not None else ''
                    model = str(row[1]).strip() if row[1] is not None else ''
                    if code and model:
                        self.model_lookup_cache[code[:8]] = model
                wb.close()
            else:
                print("[MODEL_LOOKUP] pandas/openpyxl unavailable. Manual model mode only.")
                return

            print(f"[MODEL_LOOKUP] Loaded {len(self.model_lookup_cache)} model mappings")
        except Exception as e:
            print(f"[MODEL_LOOKUP] Failed to load lookup file: {e}")
            self.model_lookup_cache = {}

    def resolve_model_from_barcode(self, barcode):
        prefix = (barcode or "").strip()[:8].upper()
        if not prefix:
            return "UNKNOWN", prefix
        model = self.model_lookup_cache.get(prefix)
        if model:
            return model.strip(), prefix
        return "UNKNOWN", prefix


    def flash_barcode_feedback(self):
        """Provide visual feedback for barcode scan"""
        original_bg = self.barcode_panel.cget('bg')
        self.barcode_panel.configure(bg='light green')
        self.root.after(200, lambda: self.barcode_panel.configure(bg=original_bg))

    def load_qa_models(self):
        """Loads the defined cooker models from JSON."""
        if os.path.exists(MODELS_JSON_FILE):
            try:
                with open(MODELS_JSON_FILE, 'r') as f:
                    self.known_models = json.load(f)
            except Exception as e:
                print(f"Error loading models: {e}")
                self.known_models = {}
        else:
            self.known_models = {}

    def load_roi_settings(self):
        """Load per-model ROI settings from JSON file."""
        try:
            if os.path.exists(ROI_SETTINGS_FILE):
                with open(ROI_SETTINGS_FILE, 'r') as f:
                    self.roi_settings = json.load(f)
            else:
                self.roi_settings = {}
        except Exception as e:
            print(f"Error loading ROI settings: {e}")
            self.roi_settings = {}

    def save_roi_settings(self):
        """Persist ROI settings to JSON file."""
        try:
            with open(ROI_SETTINGS_FILE, 'w') as f:
                json.dump(self.roi_settings, f, indent=4)
        except Exception as e:
            print(f"Error saving ROI settings: {e}")

    def load_timing_settings(self):
        """Load timing settings from disk; keep defaults on first run or parse errors."""
        try:
            if not os.path.exists(TIMING_SETTINGS_FILE):
                return
            with open(TIMING_SETTINGS_FILE, 'r') as f:
                data = json.load(f)
            self.product_detection_threshold.set(float(data.get('product_detection_threshold', self.product_detection_threshold.get())))
            self.product_exit_hold_time.set(float(data.get('product_exit_hold_time', self.product_exit_hold_time.get())))
            self.stable_result_time.set(float(data.get('stable_result_time', self.stable_result_time.get())))
            self.auto_reset_time.set(float(data.get('auto_reset_time', self.auto_reset_time.get())))
            self.trigger_cooldown_seconds.set(float(data.get('trigger_cooldown_seconds', self.trigger_cooldown_seconds.get())))
        except Exception as e:
            print(f"Error loading timing settings: {e}")

    def save_timing_settings(self):
        """Persist current timing settings to disk."""
        try:
            data = {
                'product_detection_threshold': float(self.product_detection_threshold.get()),
                'product_exit_hold_time': float(self.product_exit_hold_time.get()),
                'stable_result_time': float(self.stable_result_time.get()),
                'auto_reset_time': float(self.auto_reset_time.get()),
                'trigger_cooldown_seconds': float(self.trigger_cooldown_seconds.get())
            }
            with open(TIMING_SETTINGS_FILE, 'w') as f:
                json.dump(data, f, indent=4)
        except Exception as e:
            print(f"Error saving timing settings: {e}")

    def on_app_close(self):
        """Save persistent settings and close app gracefully."""
        try:
            self.save_timing_settings()
        finally:
            try:
                self.stop_webcam()
            except Exception:
                pass
            try:
                self.sound_manager.stop()
            except Exception:
                pass
            self.root.destroy()

    def apply_model_roi(self, model_name):
        """Apply saved ROI for a given model name if present."""
        if not model_name:
            return
        cfg = self.roi_settings.get(model_name)
        if cfg:
            try:
                self.roi_x.set(int(cfg.get('x', 0)))
                self.roi_y.set(int(cfg.get('y', 0)))
                self.roi_w.set(int(cfg.get('w', 640)))
                self.roi_h.set(int(cfg.get('h', 480)))
                self.roi_enabled.set(bool(cfg.get('enabled', True)))
                self.trigger_margin.set(int(cfg.get('trigger_margin', self.trigger_margin.get())))
                self.trigger_left_enabled.set(bool(cfg.get('trigger_left_enabled', True)))
                self.trigger_right_enabled.set(bool(cfg.get('trigger_right_enabled', False)))
                self.trigger_up_enabled.set(bool(cfg.get('trigger_up_enabled', False)))
                self.trigger_down_enabled.set(bool(cfg.get('trigger_down_enabled', False)))
                self.trigger_motion_threshold_pixels.set(int(cfg.get('trigger_motion_threshold_pixels', self.trigger_motion_threshold_pixels.get())))
                self.trigger_motion_threshold_percent.set(float(cfg.get('trigger_motion_threshold_percent', self.trigger_motion_threshold_percent.get())))
                self.trigger_min_frames.set(int(cfg.get('trigger_min_frames', self.trigger_min_frames.get())))
                self.trigger_cooldown_seconds.set(float(cfg.get('trigger_cooldown_seconds', self.trigger_cooldown_seconds.get())))
                self.show_gui_message(f"✅ ROI loaded for model '{model_name}'", "success")
            except Exception as e:
                print(f"Error applying ROI for {model_name}: {e}")
        else:
            # If no saved ROI, don't change current values but notify
            self.show_gui_message(f"ℹ️ No saved ROI for model '{model_name}'", "info")

    def save_roi_for_current_model(self):
        """Save current ROI settings for the selected model."""
        model_name = self.current_target_model_name.get()
        if not model_name:
            messagebox.showwarning("No Model", "Please select a model to save ROI for.")
            return
        cfg = {
            'x': int(self.roi_x.get()),
            'y': int(self.roi_y.get()),
            'w': int(self.roi_w.get()),
            'h': int(self.roi_h.get()),
            'enabled': bool(self.roi_enabled.get()),
            'trigger_margin': int(self.trigger_margin.get()),
            'trigger_left_enabled': bool(self.trigger_left_enabled.get()),
            'trigger_right_enabled': bool(self.trigger_right_enabled.get()),
            'trigger_up_enabled': bool(self.trigger_up_enabled.get()),
            'trigger_down_enabled': bool(self.trigger_down_enabled.get()),
            'trigger_motion_threshold_pixels': int(self.trigger_motion_threshold_pixels.get()),
            'trigger_motion_threshold_percent': float(self.trigger_motion_threshold_percent.get()),
            'trigger_min_frames': int(self.trigger_min_frames.get()),
            'trigger_cooldown_seconds': float(self.trigger_cooldown_seconds.get())
        }
        self.roi_settings[model_name] = cfg
        self.save_roi_settings()
        self.show_gui_message(f"✅ Saved ROI for model '{model_name}'", "success")

    def save_qa_models(self):
        """Saves current models to JSON."""
        try:
            with open(MODELS_JSON_FILE, 'w') as f:
                json.dump(self.known_models, f, indent=4)
        except Exception as e:
            messagebox.showerror("Save Error", f"Could not save models: {e}")

    def _get_run_dir(self):
        """Return today's run directory path (YYYY-MM-DD)."""
        return os.path.join(OUTPUT_DIR, datetime.now().strftime("%Y-%m-%d"))

    def _ensure_run_dirs(self):
        """Create run directory and pass/fail subfolders if missing."""
        run_dir = self._get_run_dir()
        passed_dir = os.path.join(run_dir, "passed_images")
        failed_dir = os.path.join(run_dir, "failed_images")
        os.makedirs(passed_dir, exist_ok=True)
        os.makedirs(failed_dir, exist_ok=True)
        return run_dir, passed_dir, failed_dir

    def _get_excel_path(self):
        """Return Excel file path for current run/day."""
        run_dir, _, _ = self._ensure_run_dirs()
        return os.path.join(run_dir, EXCEL_FILE)

    def _ensure_excel_file(self, excel_path):
        """Create Excel file with headers if it doesn't exist."""
        if not OPENPYXL_AVAILABLE:
            raise RuntimeError("openpyxl is required for Excel persistence.")
        if os.path.exists(excel_path):
            return
        wb = Workbook()
        ws = wb.active
        ws.append(EXCEL_HEADERS)
        wb.save(excel_path)

    def append_result_to_excel(self, barcode):
        """Append a single processed item to the Excel log immediately."""
        if not OPENPYXL_AVAILABLE:
            self.show_gui_message("❌ openpyxl not installed; cannot persist results.", "error")
            return
        item = self.barcode_queue.get_item(barcode)
        if not item:
            return
        excel_path = self._get_excel_path()
        self._ensure_excel_file(excel_path)
        wb = load_workbook(excel_path)
        ws = wb.active
        ws.append([
            item.get("barcode", ""),
            item.get("timestamp", ""),
            item.get("status", ""),
            item.get("qa_result") or "",
            item.get("processed_time") or "",
            "Yes" if item.get("image_saved") else "No"
        ])
        wb.save(excel_path)

    def save_product_image(self, barcode, image, result):
        """
        Saves the captured frame to a local directory.
        Filename: [barcode]_[result]_[timestamp].jpg
        """
        try:
            # 1. Create dated run folders and pass/fail subfolders
            _, passed_dir, failed_dir = self._ensure_run_dirs()
            save_dir = passed_dir if result == "PASS" else failed_dir

            # 2. Construct filename 
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"{barcode}_{result}_{timestamp}.jpg"
            filepath = os.path.join(save_dir, filename)

            # 3. Draw barcode and result text onto a copy
            try:
                h, w = image.shape[:2]
                overlay = image.copy()
                
                # ===========================================
                # OPTION 1: BOTTOM (Original position)
                # ===========================================
                """
                rect_h = max(40, int(h * 0.08))
                y0 = h - rect_h
                # Darken bottom strip
                cv2.rectangle(overlay, (0, y0), (w, h), (0, 0, 0), -1)
                alpha = 0.55
                cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
                
                # Prepare texts
                timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                text_barcode = f"Barcode: {barcode}"
                text_state = f"Result: {result}"
                text_time = f"{timestamp}"
                
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 0.6 if w < 1000 else 0.9
                thickness = 2
                
                # Draw barcode (left), timestamp (right), and state (below barcode)
                cv2.putText(image, text_barcode, (10, y0 + int(rect_h * 0.45)), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
                state_color = (0, 200, 0) if result == "PASS" else (0, 0, 255)
                cv2.putText(image, text_state, (10, y0 + int(rect_h * 0.85)), font, scale, state_color, thickness, cv2.LINE_AA)
                # Right-align timestamp
                (tx_w, _), _ = cv2.getTextSize(text_time, font, scale * 0.9, max(1, thickness - 1))
                cv2.putText(image, text_time, (w - tx_w - 10, y0 + int(rect_h * 0.6)), font, scale * 0.9, (200, 200, 200), max(1, thickness - 1), cv2.LINE_AA)
                """
                
                # ===========================================
                # OPTION 2: TOP
                # ===========================================
                
                rect_h = max(40, int(h * 0.08))
                y0 = 0
                # Darken top strip
                cv2.rectangle(overlay, (0, y0), (w, rect_h), (0, 0, 0), -1)
                alpha = 0.55
                cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
                
                # Prepare texts
                timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                text_barcode = f"Barcode: {barcode}"
                text_state = f"Result: {result}"
                text_time = f"{timestamp}"
                
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 0.6 if w < 1000 else 0.9
                thickness = 2
                
                # Draw barcode (left), timestamp (right), and state (below barcode)
                cv2.putText(image, text_barcode, (10, y0 + int(rect_h * 0.45)), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
                state_color = (0, 200, 0) if result == "PASS" else (0, 0, 255)
                cv2.putText(image, text_state, (10, y0 + int(rect_h * 0.85)), font, scale, state_color, thickness, cv2.LINE_AA)
                # Right-align timestamp
                (tx_w, _), _ = cv2.getTextSize(text_time, font, scale * 0.9, max(1, thickness - 1))
                cv2.putText(image, text_time, (w - tx_w - 10, y0 + int(rect_h * 0.6)), font, scale * 0.9, (200, 200, 200), max(1, thickness - 1), cv2.LINE_AA)
                
                
                # ===========================================
                # OPTION 3: LEFT SIDE (Vertical strip)
                # ===========================================
                """
                strip_w = max(120, int(w * 0.15))
                x0 = 0
                # Darken left strip
                cv2.rectangle(overlay, (x0, 0), (strip_w, h), (0, 0, 0), -1)
                alpha = 0.55
                cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
                
                # Prepare texts
                timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                text_barcode = f"Barcode: {barcode}"
                text_state = f"Result: {result}"
                text_time = f"{timestamp}"
                
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 0.5 if w < 1000 else 0.7
                thickness = 2
                
                # Stack texts vertically on left side
                y_pos = int(h * 0.1)
                cv2.putText(image, text_barcode, (10, y_pos), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
                state_color = (0, 200, 0) if result == "PASS" else (0, 0, 255)
                cv2.putText(image, text_state, (10, y_pos + 35), font, scale, state_color, thickness, cv2.LINE_AA)
                cv2.putText(image, text_time, (10, y_pos + 70), font, scale * 0.8, (200, 200, 200), max(1, thickness - 1), cv2.LINE_AA)
                """
                
                # ===========================================
                # OPTION 4: RIGHT SIDE (Vertical strip)
                # ===========================================
                """
                strip_w = max(120, int(w * 0.15))
                x0 = w - strip_w
                # Darken right strip
                cv2.rectangle(overlay, (x0, 0), (w, h), (0, 0, 0), -1)
                alpha = 0.55
                cv2.addWeighted(overlay, alpha, image, 1 - alpha, 0, image)
                
                # Prepare texts
                timestamp = datetime.now().strftime('%Y-%m-%d %H:%M:%S')
                text_barcode = f"Barcode: {barcode}"
                text_state = f"Result: {result}"
                text_time = f"{timestamp}"
                
                font = cv2.FONT_HERSHEY_SIMPLEX
                scale = 0.5 if w < 1000 else 0.7
                thickness = 2
                
                # Stack texts vertically on right side (right-aligned)
                y_pos = int(h * 0.1)
                
                # Calculate text widths for right alignment
                (barcode_w, _), _ = cv2.getTextSize(text_barcode, font, scale, thickness)
                (state_w, _), _ = cv2.getTextSize(text_state, font, scale, thickness)
                (time_w, _), _ = cv2.getTextSize(text_time, font, scale * 0.8, max(1, thickness - 1))
                
                # Right-align text within the strip
                cv2.putText(image, text_barcode, (w - barcode_w - 10, y_pos), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
                state_color = (0, 200, 0) if result == "PASS" else (0, 0, 255)
                cv2.putText(image, text_state, (w - state_w - 10, y_pos + 35), font, scale, state_color, thickness, cv2.LINE_AA)
                cv2.putText(image, text_time, (w - time_w - 10, y_pos + 70), font, scale * 0.8, (200, 200, 200), max(1, thickness - 1), cv2.LINE_AA)
            """    

            except Exception as e:
                # If overlay drawing fails, continue to save original image
                print(f"Warning: Could not draw overlay - {e}")
                pass

            # 4. Save the image
            cv2.imwrite(filepath, image)
            print(f"Image saved: {filepath}")
            
        except Exception as e:
            print(f"Error saving image: {e}")

    def save_to_excel(self):
        """Save queue data to Excel/CSV file"""
        try:
            queue_data = self.barcode_queue.get_queue()
            if not queue_data:
                self.show_gui_message("ℹ️ No data to export - queue is empty", "info")
                return
            
            # Prepare data for export
            export_data = []
            for item in queue_data:
                export_data.append({
                    "Barcode": item["barcode"],
                    "Timestamp": item["timestamp"],
                    "Status": item["status"],
                    "QA_Result": item["qa_result"] or "",
                    "Processed_Time": item["processed_time"] or "",
                    "Image_Saved": "Yes" if item["image_saved"] else "No"
                })
            
            # Save to Excel if pandas available, otherwise CSV
            if PANDAS_AVAILABLE:
                df = pd.DataFrame(export_data)
                df.to_excel(EXCEL_FILE, index=False)
                self.show_gui_message(f"✅ Data exported to {EXCEL_FILE} ({len(export_data)} records)", "success")
            else:
                with open(CSV_FILE, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=export_data[0].keys())
                    writer.writeheader()
                    writer.writerows(export_data)
                self.show_gui_message(f"✅ Data exported to {CSV_FILE} ({len(export_data)} records)", "success")
                
        except Exception as e:
            self.show_gui_message(f"❌ Error exporting data: {str(e)[:50]}...", "error")

    def build_ui(self):
        lang = self.language_var.get()
        # Main container
        main_container = tk.PanedWindow(self.root, orient=tk.HORIZONTAL, sashrelief=tk.RAISED, sashwidth=5)
        main_container.pack(fill=tk.BOTH, expand=True, padx=5, pady=5)
        
        # Left panel for video/image display
        left_panel = tk.Frame(main_container, bg='#202020')
        main_container.add(left_panel, width=900)
        
        # Right panel for barcode queue
        right_panel = tk.Frame(main_container, bg='#f0f0f0')
        main_container.add(right_panel, width=400)
        
        # Configure left panel grid
        left_panel.grid_rowconfigure(1, weight=1)  # Canvas row expands
        left_panel.grid_columnconfigure(0, weight=1)
        
        # --- Top Control Panel ---
        top = tk.Frame(left_panel, relief=tk.RAISED, borderwidth=1, bg='#f0f0f0')
        top.grid(row=0, column=0, sticky="ew", padx=5, pady=5)
        
        # Row 1: System Controls
        row1 = tk.Frame(top, bg='#f0f0f0')
        row1.pack(side=tk.TOP, fill=tk.X, pady=2)

        self.load_model_btn = tk.Button(row1, text=UI_TEXTS[lang]["load_yolo"], command=self.load_model, bg="#e1e1e1")
        self.load_model_btn.pack(side=tk.LEFT, padx=2)
        self.browse_btn = tk.Button(row1, text=UI_TEXTS[lang]["browse"], command=self.choose_model_file)
        self.browse_btn.pack(side=tk.LEFT, padx=2)
        self.load_model_roi_btn = tk.Button(row1, text=UI_TEXTS[lang]["load_model_roi"], command=lambda: self.apply_model_roi(self.current_target_model_name.get()))
        self.load_model_roi_btn.pack(side=tk.LEFT, padx=2)
        self.save_roi_btn = tk.Button(row1, text=UI_TEXTS[lang]["save_roi_to_model"], command=self.save_roi_for_current_model, bg="#ddffdd")
        self.save_roi_btn.pack(side=tk.LEFT, padx=2)
        self.device_label = tk.Label(row1, text=self.device_label_text, fg="blue", bg='#f0f0f0')
        self.device_label.pack(side=tk.LEFT, padx=5)

        self.webcam_btn = tk.Button(row1, text=UI_TEXTS[lang]["start_cam"], command=self.start_webcam_mode, state=tk.DISABLED, bg="#d1ffd1")
        self.webcam_btn.pack(side=tk.LEFT, padx=5)
        self.stop_btn = tk.Button(row1, text=UI_TEXTS[lang]["stop_cam"], command=self.stop_webcam, state=tk.DISABLED, bg="#ffd1d1")
        self.stop_btn.pack(side=tk.LEFT, padx=2)
        self.pic_btn = tk.Button(row1, text=UI_TEXTS[lang]["img_mode"], command=self.open_picture_mode, state=tk.DISABLED)
        self.pic_btn.pack(side=tk.LEFT, padx=5)

        # Row 2: Inference Settings
        row2 = tk.Frame(top, bg='#f0f0f0')
        row2.pack(side=tk.TOP, fill=tk.X, pady=5)
        
        self.conf_label = tk.Label(row2, text=UI_TEXTS[lang]["conf"], bg='#f0f0f0')
        self.conf_label.pack(side=tk.LEFT)
        tk.Scale(row2, variable=self.conf_thres, from_=0.0, to=1.0, resolution=0.01, 
                orient=tk.HORIZONTAL, length=100, bg='#f0f0f0').pack(side=tk.LEFT, padx=2)
        
        self.size_label = tk.Label(row2, text=UI_TEXTS[lang]["size"], bg='#f0f0f0')
        self.size_label.pack(side=tk.LEFT, padx=(10,0))
        tk.Entry(row2, textvariable=self.imgsz, width=5).pack(side=tk.LEFT)

        self.skip_label = tk.Label(row2, text=UI_TEXTS[lang]["skip"], bg='#f0f0f0')
        self.skip_label.pack(side=tk.LEFT, padx=(10,0))
        tk.Spinbox(row2, from_=1, to=30, textvariable=self.frame_skip, width=3).pack(side=tk.LEFT)

        self.backend_label = tk.Label(row2, text=UI_TEXTS[lang]["backend"], bg='#f0f0f0')
        self.backend_label.pack(side=tk.LEFT, padx=(10, 0))
        self.backend_combo = ttk.Combobox(row2, textvariable=self.backend_mode, values=["cpu", "nvidia"], state="readonly", width=8)
        self.backend_combo.pack(side=tk.LEFT, padx=(2, 6))
        self.backend_combo.bind('<<ComboboxSelected>>', lambda e: self._refresh_backend())

        self.language_label = tk.Label(row2, text=UI_TEXTS[lang]["language"], bg='#f0f0f0')
        self.language_label.pack(side=tk.LEFT, padx=(8, 0))
        self.language_combo = ttk.Combobox(row2, textvariable=self.language_var, values=["en", "fa"], state="readonly", width=5)
        self.language_combo.pack(side=tk.LEFT, padx=(2, 6))
        self.language_combo.bind('<<ComboboxSelected>>', lambda e: self.apply_language())

        self.roi_btn = tk.Button(row2, text=UI_TEXTS[lang]["roi_settings"], command=self.open_roi_settings)
        self.roi_btn.pack(side=tk.LEFT, padx=(10, 0))
        self.timing_btn = tk.Button(row2, text=UI_TEXTS[lang]["timing_settings"], command=self.open_timing_settings)
        self.timing_btn.pack(side=tk.LEFT, padx=5)

        self.fps_label = tk.Label(row2, textvariable=self.fps_var, font=("Arial", 10, "bold"), bg='#f0f0f0')
        self.fps_label.pack(side=tk.RIGHT, padx=10)


        # --- QA Control Panel ---
        self.qa_frame = tk.LabelFrame(left_panel, text=UI_TEXTS[lang]["qa_spec_manager"], bg="#f0f0f0")
        self.qa_frame.grid(row=2, column=0, sticky="ew", padx=5, pady=5)

        self.active_model_label = tk.Label(self.qa_frame, text=UI_TEXTS[lang]["select_active_model"], bg="#f0f0f0")
        self.active_model_label.pack(side=tk.LEFT, padx=5)
        
        self.model_combo = ttk.Combobox(self.qa_frame, textvariable=self.current_target_model_name, state="readonly", width=20)
        self.update_combo_values()
        self.model_combo.pack(side=tk.LEFT, padx=5)
        # Bind selection to apply per-model ROI automatically
        self.model_combo.bind('<<ComboboxSelected>>', lambda e: self._set_active_model(self.current_target_model_name.get(), source='manual'))

        self.edit_models_btn = tk.Button(self.qa_frame, text=UI_TEXTS[lang]["edit_create_models"], command=self.open_model_editor)
        self.edit_models_btn.pack(side=tk.LEFT, padx=10)

        self.status_label = tk.Label(self.qa_frame, textvariable=self.status_var, font=("Arial", 14, "bold"), fg="orange", bg="#f0f0f0")
        self.status_label.pack(side=tk.RIGHT, padx=20)

        # --- Main Canvas with Scrollbar ---
        canvas_frame = tk.Frame(left_panel, bg="#202020")
        canvas_frame.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        
        # Add scrollbars
        v_scrollbar = tk.Scrollbar(canvas_frame, orient=tk.VERTICAL)
        h_scrollbar = tk.Scrollbar(canvas_frame, orient=tk.HORIZONTAL)
        
        self.canvas = tk.Label(left_panel, bg="#202020")
        self.canvas.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
            
        canvas_frame.grid_rowconfigure(0, weight=1)
        canvas_frame.grid_columnconfigure(0, weight=1)

        # --- Bottom Navigation ---
        bot = tk.Frame(left_panel)
        bot.grid(row=3, column=0, sticky="ew", padx=5, pady=5)
        
        self.prev_btn = tk.Button(bot, text=UI_TEXTS[lang]["prev"], command=self.prev_image, state=tk.DISABLED, height=2)
        self.prev_btn.pack(side=tk.LEFT, padx=2)
        self.next_btn = tk.Button(bot, text=UI_TEXTS[lang]["next"], command=self.next_image, state=tk.DISABLED, height=2)
        self.next_btn.pack(side=tk.LEFT, padx=2)
        
        tk.Label(bot, text="").pack(side=tk.LEFT, expand=True)  # Spacer
        
        self.save_btn = tk.Button(bot, text=UI_TEXTS[lang]["save_snapshot"], command=self.save_current, state=tk.DISABLED, height=2)
        self.save_btn.pack(side=tk.RIGHT, padx=2)
        
        # --- Right Panel: Barcode Control System ---
        self.barcode_panel = tk.LabelFrame(right_panel, text=UI_TEXTS[lang]["queue"], 
                                          font=("Arial", 12, "bold"), bg='#f0f0f0', padx=10, pady=10)
        self.barcode_panel.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Queue Status
        status_frame = tk.Frame(self.barcode_panel, bg='#f0f0f0')
        status_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.queue_status_label = tk.Label(status_frame, textvariable=self.queue_status_var, 
                                          font=("Arial", 10, "bold"), bg='#f0f0f0', fg='dark blue')
        self.queue_status_label.pack(side=tk.LEFT)
        
        # Barcode Status
        self.barcode_status_label = tk.Label(status_frame, textvariable=self.barcode_status_var, 
                                            font=("Arial", 10), bg='#f0f0f0', fg='dark green')
        self.barcode_status_label.pack(side=tk.RIGHT)
        
        # barcode terminal optional
        # GUI Message Display Area
        message_frame = tk.Frame(self.barcode_panel, bg='#f0f0f0')
        message_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.message_label = tk.Label(
            message_frame, 
            textvariable=self.gui_message_var,
            font=("Arial", 6),
            bg='#f0f0f0',
            fg='black',
            wraplength=350,
            justify=tk.LEFT,
            height=1,
            relief=tk.SUNKEN,
            borderwidth=1
        )
        self.message_label.pack(fill=tk.X, padx=5, pady=5)
        
        # Barcode Controls (rearranged by logical groups)
        controls_frame = tk.Frame(self.barcode_panel, bg='#f0f0f0')
        controls_frame.pack(fill=tk.X, pady=(0, 10))

        controls_row1 = tk.Frame(controls_frame, bg='#f0f0f0')
        controls_row1.pack(fill=tk.X, pady=(0, 4))
        self.scanner_check = tk.Checkbutton(controls_row1, text=UI_TEXTS[lang]["enable_scanner"], variable=self.barcode_mode, bg='#f0f0f0')
        self.scanner_check.pack(side=tk.LEFT, padx=(0, 10))
        self.reset_line_btn = tk.Button(controls_row1, text=UI_TEXTS[lang]["reset_line"], command=self.reset_assembly_line, bg='#ff9900', fg='white')
        self.reset_line_btn.pack(side=tk.LEFT, padx=2)
        self.export_data_btn = tk.Button(controls_row1, text=UI_TEXTS[lang]["export_data"], command=self.save_to_excel, bg='#ccffcc')
        self.export_data_btn.pack(side=tk.RIGHT, padx=2)

        controls_row2 = tk.Frame(controls_frame, bg='#f0f0f0')
        controls_row2.pack(fill=tk.X)
        self.clear_queue_btn = tk.Button(controls_row2, text=UI_TEXTS[lang]["clear_queue"], command=self.clear_barcode_queue, bg='#ffcccc')
        self.clear_queue_btn.pack(side=tk.LEFT, padx=2)
        self.remove_processed_btn = tk.Button(controls_row2, text=UI_TEXTS[lang]["remove_processed"], command=self.remove_processed_barcodes, bg='#ffffcc')
        self.remove_processed_btn.pack(side=tk.LEFT, padx=2)
        self.reinspect_btn = tk.Button(controls_row2, text=UI_TEXTS[lang]["reinspect_selected"], command=self.reinspect_selected, bg='#ccccff')
        self.reinspect_btn.pack(side=tk.LEFT, padx=2)
        self.delete_selected_btn = tk.Button(controls_row2, text=UI_TEXTS[lang]["delete_selected_row"], command=self.delete_selected_row, bg='#ffd9b3')
        self.delete_selected_btn.pack(side=tk.LEFT, padx=2)
        
        # Manual Barcode Entry
        entry_frame = tk.Frame(self.barcode_panel, bg='#f0f0f0')
        entry_frame.pack(fill=tk.X, pady=(0, 10))
        
        self.manual_entry_label = tk.Label(entry_frame, text=UI_TEXTS[lang]["manual_entry"], bg='#f0f0f0')
        self.manual_entry_label.pack(side=tk.LEFT, padx=(0, 5))
        self.manual_entry = tk.Entry(entry_frame, width=22)
        self.manual_entry.pack(side=tk.LEFT, padx=(0, 5))
        self.add_btn = tk.Button(entry_frame, text=UI_TEXTS[lang]["add"], command=self.add_manual_barcode, 
             bg='#ccccff')
        self.add_btn.pack(side=tk.LEFT)
        
        # Barcode Queue Display (Treeview)
        tree_frame = tk.Frame(self.barcode_panel)
        tree_frame.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        
        # Create Treeview with checkbox column
        columns = ('Select', 'Position', 'Barcode', 'Model', 'Time', 'Status', 'Result')
        self.barcode_tree = ttk.Treeview(tree_frame, columns=columns, show='headings', height=12)
        
        # Define headings
        self.barcode_tree.heading('Select', text='✓')
        self.barcode_tree.heading('Position', text='#')
        self.barcode_tree.heading('Barcode', text='Barcode')
        self.barcode_tree.heading('Model', text='Model')
        self.barcode_tree.heading('Time', text='Time')
        self.barcode_tree.heading('Status', text='Status')
        self.barcode_tree.heading('Result', text='Result')
        
        # Define column widths
        self.barcode_tree.column('Select', width=40, anchor='center')
        self.barcode_tree.column('Position', width=50, anchor='center')
        self.barcode_tree.column('Barcode', width=96, anchor='center')
        self.barcode_tree.column('Model', width=92, anchor='center')
        self.barcode_tree.column('Time', width=62, anchor='center')
        self.barcode_tree.column('Status', width=86, anchor='center')
        self.barcode_tree.column('Result', width=56, anchor='center')

        style = ttk.Style()
        style.configure('Compact.Treeview', font=('Arial', 8), rowheight=20)
        style.configure('Compact.Treeview.Heading', font=('Arial', 8, 'bold'))
        self.barcode_tree.configure(style='Compact.Treeview')
        
        # Add scrollbar
        tree_scrollbar = ttk.Scrollbar(tree_frame, orient=tk.VERTICAL, command=self.barcode_tree.yview)
        self.barcode_tree.configure(yscrollcommand=tree_scrollbar.set)
        
        self.barcode_tree.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        tree_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Bind user interactions with the tree/scrollbar to temporarily suppress auto-scrolling
        def _on_user_scroll(event=None):
            try:
                # Suppress auto-scroll for 10 seconds after any manual scroll/interaction
                self.user_scrolled_until = time.time() + 10
            except Exception:
                pass

        # Bind click handler for checkbox toggling
        def _on_tree_click(event):
            _on_user_scroll(event)
            item = self.barcode_tree.identify('item', event.x, event.y)
            column = self.barcode_tree.identify_column(event.x)
            if item and column == '#1':  # Click on Select column
                vals = self.barcode_tree.item(item, 'values')
                if len(vals) > 2:
                    barcode = str(vals[2])  # Barcode is now in column index 2
                    # Toggle checkbox state
                    self.barcode_checkbox_states[barcode] = not self.barcode_checkbox_states.get(barcode, False)
                    self.update_barcode_display()
        
        # Mouse wheel (Windows/macOS) and keyboard navigation
        self.barcode_tree.bind('<MouseWheel>', _on_user_scroll)
        self.barcode_tree.bind('<Button-4>', _on_user_scroll)
        self.barcode_tree.bind('<Button-5>', _on_user_scroll)
        self.barcode_tree.bind('<Button-1>', _on_tree_click)  # Click on checkbox
        self.barcode_tree.bind('<Key>', _on_user_scroll)
        try:
            tree_scrollbar.bind('<ButtonPress-1>', _on_user_scroll)
        except Exception:
            pass
        
        # Configure tags for coloring
        self.barcode_tree.tag_configure('pending', background='#ffffcc')  # Light yellow
        self.barcode_tree.tag_configure('processing', background='#cce5ff')  # Light blue
        self.barcode_tree.tag_configure('pass', background='#d4ffd4')  # Light green
        self.barcode_tree.tag_configure('fail', background='#ffd4d4')  # Light red
        self.barcode_tree.tag_configure('fail_blocked', background='#ff9999')  # Darker red for blocked

        # Missing Parts section moved to Queue panel (replaces status-like side display)
        self.missing_parts_frame = tk.LabelFrame(self.barcode_panel, text=UI_TEXTS[lang]["missing_parts_title"], font=("Arial", 11, "bold"), bg='#FFFFFF', fg='#cc0000', padx=14, pady=18, relief=tk.GROOVE, borderwidth=2)
        self.missing_parts_frame.pack(fill=tk.X, pady=(0, 8))
        self.missing_parts_label = tk.Label(
            self.missing_parts_frame,
            textvariable=self.missing_parts_var,
            font=("Arial", 12, "bold"),
            bg='#FFFFFF',
            fg='#cc0000',
            anchor='w',
            justify=tk.LEFT,
            wraplength=3000
        )
        self.missing_parts_label.pack(fill=tk.X)
        
        # Statistics Frame
        stats_frame = tk.Frame(self.barcode_panel, bg='#f0f0f0')
        stats_frame.pack(fill=tk.X, pady=(5, 0))
        
        self.stats_label = tk.Label(stats_frame, text="", bg='#f0f0f0', font=("Arial", 9))
        self.stats_label.pack()

    def update_combo_values(self):
        """Refreshes the dropdown list."""
        names = sorted(list(self.known_models.keys()))
        if "UNKNOWN" not in names:
            names.append("UNKNOWN")
        self.model_combo['values'] = names
        if names and not self.current_target_model_name.get():
            self.model_combo.current(0)
        elif not names:
            self.current_target_model_name.set("")

    def update_barcode_display(self):
        """Update the barcode queue display (FIFO - oldest first)"""
        queue = self.barcode_queue.get_queue()
        stats = self.barcode_queue.get_statistics()
        
        # Update queue status
        self.queue_status_var.set(f"Queue: {stats['total']} items")
        
        # Update statistics label with assembly line state
        stats_text = (f"Total: {stats['total']} | "
                    f"Pending: {stats['pending']} | "
                    f"Failed: {stats['failed']} | "  # NEW
                    f"Processing: {stats['processing']} | "
                    f"Processed: {stats['processed']} | "
                    f"Pass: {stats['passed']} | "
                    f"State: {self.assembly_state}")
        self.stats_label.config(text=stats_text)
        
        # Clear existing items
        for item in self.barcode_tree.get_children():
            self.barcode_tree.delete(item)
        
        # Add items (oldest first - FIFO)
        for i, entry in enumerate(queue, 1):
            # Determine tag based on status and assembly line state
            if entry['barcode'] == self.current_product_under_camera:
                if self.assembly_state == "FAIL":
                    tag = 'fail_blocked'
                elif self.assembly_state == "PROCESSING":
                    tag = 'processing'
                elif self.assembly_state == "PASS":
                    tag = 'pass'
                else:
                    tag = 'pending'
            elif entry['status'] == 'processed':
                if entry['qa_result'] == 'PASS':
                    tag = 'pass'
                else:
                    tag = ''
            elif entry['status'] == 'failed':  # NEW: Handle failed status
                tag = 'fail'
            else:
                tag = 'pending'
            
            # Shorten timestamp for display
            display_time = entry['timestamp'].split()[1] if ' ' in entry['timestamp'] else entry['timestamp']
            
            # Format status display
            if entry['barcode'] == self.current_product_under_camera:
                status_display = f"{entry['status'].upper()} ({self.assembly_state})"
            else:
                status_display = entry['status'].upper()
            
            # Checkbox display
            is_checked = self.barcode_checkbox_states.get(entry['barcode'], False)
            checkbox_display = '☑' if is_checked else '☐'
            
            # Insert row with model name
            self.barcode_tree.insert('', 'end', values=(
                checkbox_display,            # Select
                i,                            # Position
                entry['barcode'],              # Barcode
                entry.get('model_name', 'UNKNOWN'),  # Model
                display_time,                  # Time
                status_display,                # Status
                str(entry.get('qa_result', '')) # Result
            ), tags=(tag,))
        
        # Auto-scroll to the item currently being processed so the list follows the barcode
        try:
            # If the user manually scrolled recently, respect that for 10 seconds
            if time.time() < getattr(self, 'user_scrolled_until', 0):
                # skip auto-scroll to avoid fighting the user's view
                pass
            else:
                if self.current_product_under_camera:
                    for child in self.barcode_tree.get_children():
                        vals = self.barcode_tree.item(child, 'values')
                        # vals[2] is the Barcode column (after Select and Position columns)
                        if len(vals) > 2 and str(vals[2]) == str(self.current_product_under_camera):
                            self.barcode_tree.see(child)
                            # highlight selection so user sees it
                            try:
                                self.barcode_tree.selection_set(child)
                                self.barcode_tree.focus(child)
                            except Exception:
                                pass
                            break
        except Exception as e:
            print(f"Error auto-scrolling barcode list: {e}")

        # Schedule next update
        self.root.after(1000, self.update_barcode_display)

    def update_barcode_listbox(self):
        """Compatibility method"""
        self.update_barcode_display()

    def clear_barcode_queue(self):
        """Clear the barcode queue"""
        self.barcode_queue.clear_queue()
        self.barcode_checkbox_states.clear()  # Clear checkbox states
        self.barcode_status_var.set("Barcode: Queue cleared")
        self.show_gui_message("🔄 Barcode queue cleared", "info")
        self.update_barcode_display()

    def remove_processed_barcodes(self):
        """Remove all processed items from queue"""
        before_queue = self.barcode_queue.get_queue()
        self.barcode_queue.remove_processed()
        after_queue = self.barcode_queue.get_queue()
        
        # Find removed barcodes and clean up their checkbox states
        after_barcodes = {item['barcode'] for item in after_queue}
        for before_item in before_queue:
            if before_item['barcode'] not in after_barcodes:
                self.barcode_checkbox_states.pop(before_item['barcode'], None)
        
        removed_count = len(before_queue) - len(after_queue)
        
        self.barcode_status_var.set("Barcode: Processed items removed")
        if removed_count > 0:
            self.show_gui_message(f"✅ Removed {removed_count} processed items from queue", "success")
        else:
            self.show_gui_message("ℹ️ No processed items to remove", "info")
        self.update_barcode_display()
    
    def delete_selected_row(self):
        """Delete all checkbox-selected barcode rows from table and internal queue safely."""
        checked_barcodes = [barcode for barcode, is_checked in self.barcode_checkbox_states.items() if is_checked]
        if not checked_barcodes:
            return

        removed_count = 0
        for barcode in list(checked_barcodes):
            removed = self.barcode_queue.remove_barcode(barcode)
            self.barcode_checkbox_states.pop(barcode, None)
            if removed:
                removed_count += 1
                if self.current_product_under_camera == barcode:
                    self.current_product_under_camera = None
                    self.assembly_state = "STANDBY"

        if removed_count > 0:
            self.show_gui_message(f"🗑️ Deleted {removed_count} selected row(s)", "info")
            self.update_barcode_display()

    def reinspect_selected(self):
        """Prepare a previously processed barcode for re-inspection.
        User checks the checkbox of a row in the Treeview and this will mark it pending and start processing it.
        """
        # Find checked barcodes
        checked_barcodes = [barcode for barcode, is_checked in self.barcode_checkbox_states.items() if is_checked]
        
        if not checked_barcodes:
            self.show_gui_message("⚠️ No barcode selected for re-inspection", "warning")
            return
        
        if len(checked_barcodes) > 1:
            self.show_gui_message("⚠️ Please select only one barcode for re-inspection", "warning")
            return
        
        barcode = checked_barcodes[0]

        # Find the actual queue item reference
        target_item = None
        for item in self.barcode_queue.queue:
            if item.get('barcode') == barcode:
                target_item = item
                break

        if not target_item:
            self.show_gui_message(f"⚠️ Barcode {barcode} not found in queue", "warning")
            return

        # Only allow re-inspection for items that previously passed (or allow any?)
        if target_item.get('qa_result') != 'PASS':
            if not messagebox.askyesno("Confirm Re-inspect", f"Selected barcode {barcode} is not marked PASS. Proceed to re-inspect?"):
                return

        # If another product is currently being inspected, confirm override
        if self.current_product_under_camera and self.current_product_under_camera != barcode:
            if not messagebox.askyesno("Override Current", f"Product {self.current_product_under_camera} is currently being inspected. Override and re-inspect {barcode}?"):
                return

        # Reset item state for re-inspection
        with self.barcode_queue.scan_lock:
            target_item['status'] = 'pending'
            target_item['qa_result'] = None
            target_item['image_saved'] = False
            target_item['processed_time'] = None

        # Make this the current product and start processing
        self.current_product_under_camera = barcode
        self.barcode_queue.mark_as_processing(barcode)
        self.assembly_state = 'PROCESSING'
        now = time.time()
        self.processing_start_time = now
        self.result_start_time = now
        self.last_stable_result = None

        self.status_var.set(f"RE-INSPECTING: {barcode}")
        self.barcode_status_var.set(f"Re-inspecting: {barcode}")
        self.show_gui_message(f"🔁 Re-inspection started for {barcode}", "important")
        
        # Uncheck the checkbox after selection
        self.barcode_checkbox_states[barcode] = False
        self.update_barcode_display()
    

    def show_gui_message(self, message, msg_type="info"):
        """Show message in GUI instead of pop-up"""
        self.gui_message_var.set(message)
        self.gui_message_type = msg_type
        
        # Set color based on message type
        colors = {
            "info": ("black", "#f0f0f0"),                # Normal messages
            "warning": ("#8B4513", "#FFF8DC"),           # Dark brown / Cornsilk
            "error": ("#8B0000", "#FFE4E1"),             # Dark red / Misty rose
            "success": ("#006400", "#F0FFF0"),           # Dark green / Honeydew
            "important": ("#000080", "#E6E6FA")          # Navy / Lavender (for critical messages)
        }
        
        fg_color, bg_color = colors.get(msg_type, ("black", "#f0f0f0"))
        self.message_label.config(fg=fg_color, bg=bg_color)
        
        # Auto-clear messages based on type
        clear_times = {
            "info": 5000,       # 5 seconds
            "success": 5000,    # 5 seconds
            "warning": 8000,    # 8 seconds
            "error": 10000,     # 10 seconds
            "important": 15000  # 15 seconds
        }
        
        clear_time = clear_times.get(msg_type, 5000)
        self.root.after(clear_time, lambda: self.clear_gui_message())
        
        print(f"[GUI MESSAGE] {msg_type.upper()}: {message}")
    
    def clear_gui_message(self):
        """Clear GUI message"""
        if self.gui_message_var.get():  # Only clear if there's a message
            self.gui_message_var.set("")
            self.message_label.config(bg='#f0f0f0', fg='black')
    
    def flash_message_background(self, bg_color="#ffffcc", duration=300):
        """Flash message background for emphasis"""
        original_bg = self.message_label.cget('bg')
        self.message_label.config(bg=bg_color)
        self.root.after(duration, lambda: self.message_label.config(bg=original_bg))

    def reset_assembly_line(self):
        """Reset assembly line after failure"""
        if self.assembly_state == "FAIL":
            # Reset the inspection for the SAME product
            current_time = time.time()
            self.processing_start_time = current_time
            self.result_start_time = current_time
            self.last_stable_result = None
            
            # Go back to PROCESSING state
            self.assembly_state = "PROCESSING"
            self.fail_lock = False
            self.awaiting_product_exit = False
            self.awaiting_next_product_entry = False
            
            # Show message in GUI instead of pop-up
            self.show_gui_message(
                f"⚠️ Line reset. Re-inspecting product: {self.current_product_under_camera}\n"
                "Please fix accessories and place under camera.",
                "warning"
            )
            
            self.status_var.set(f"RE-INSPECTING: {self.current_product_under_camera}")
            self.barcode_status_var.set(f"Fix and re-check: {self.current_product_under_camera}")
            self.flash_message_background("#FFF8DC", 500)  # Light yellow flash
            
            print(f"[ASSEMBLY] Line reset for re-inspection: {self.current_product_under_camera}")
            
        elif self.assembly_state == "PASS":
            # Manual reset from PASS state
            self.assembly_state = "STANDBY"
            self.current_product_under_camera = None
            self.awaiting_product_exit = False
            self.awaiting_next_product_entry = False
            self.status_var.set("Status: MANUALLY RESET")
            self.show_gui_message("✅ Line manually reset to STANDBY", "success")
            
        elif self.assembly_state == "PROCESSING":
            # Cancel current inspection
            if self.current_product_under_camera:
                # Find and reset the barcode status
                for item in self.barcode_queue.queue:
                    if item["barcode"] == self.current_product_under_camera:
                        item["status"] = "pending"
                        item["qa_result"] = None
                        break
            
            self.assembly_state = "STANDBY"
            self.current_product_under_camera = None
            self.awaiting_product_exit = False
            self.awaiting_next_product_entry = False
            self.status_var.set("Status: INSPECTION CANCELLED")
            self.show_gui_message("⚠️ Inspection cancelled - product remains in queue", "warning")
            
        else:
            # General reset
            self.assembly_state = "STANDBY"
            self.current_product_under_camera = None
            self.awaiting_product_exit = False
            self.awaiting_next_product_entry = False
            self.status_var.set("Status: SYSTEM RESET")
            self.show_gui_message("🔄 System reset to STANDBY", "info")

    def add_manual_barcode(self):
        """Add barcode manually via entry field"""
        barcode = self.manual_entry.get().strip()
        if barcode:
            self.process_barcode_scan(barcode)
            self.manual_entry.delete(0, tk.END)
        else:
            self.show_gui_message("⚠️ Please enter a barcode", "warning")

    # ---------------- QA Logic & Drawing ---------------- IMPORTANT
    def _set_missing_parts(self, text):
        """Update missing-parts text in queue panel and keep backward-compatible variable."""
        self.parts_status_var.set(text)
        lang = self.language_var.get()
        none_text = UI_TEXTS[lang]["missing_parts_none"]
        self.missing_parts_var.set(text if text else none_text)

    def _clear_missing_parts(self):
        """Clear missing-parts display when product is fully passed/cleared."""
        self._set_missing_parts("")

    def run_qa_check(self, detections_class_names, image, raw_frame=None):
        """
        Assembly Line State Machine (Time-Based):
        - STANDBY: No product under camera
        - PROCESSING: Product detected, evaluating for stable result
        - PASS: Product passed QA, can proceed
        - FAIL: Product failed QA, assembly line stops
        """
        target_name = self.current_target_model_name.get()
        
        if not target_name:
            self.status_var.set("Status: NO MODEL SELECTED")
            self.assembly_state = "STANDBY"
            return self.draw_overlay(image, "gray", "NO MODEL"), "gray", "NO MODEL"

        requirements = self.known_models.get(target_name)
        if requirements is None:
            self.status_var.set(f"Status: UNKNOWN MODEL ({target_name})")
            return self.draw_overlay(image, "yellow", f"UNKNOWN MODEL: {target_name}"), "orange", "UNKNOWN_MODEL"
        
        # Check if product is present (at least one part detected)
        product_present = len(detections_class_names) > 0
        
        current_time = time.time()
        
        # DEBUG: Show current mode and state
        mode_info = f"[MODE] "
        if hasattr(self, 'in_image_mode'):
            mode_info += f"in_image_mode={self.in_image_mode}, "
        mode_info += f"image_files={len(self.image_files) if self.image_files else 0}"
        print(mode_info)
        
        # Update product presence timer
        if product_present:
            self.last_product_seen_time = current_time
        
        # --- IMAGE MODE: Bypass timing logic ---
        # if hasattr(self, 'in_image_mode') and self.in_image_mode:
        # --- IMAGE MODE: Bypass timing logic ---

        # --- IMAGE MODE: Bypass timing logic ---
        if hasattr(self, 'in_image_mode') and self.in_image_mode and hasattr(self, 'image_files') and self.image_files:
            # We're in image browser mode, use immediate checking
            counts = Counter(detections_class_names)
            all_ok = True
            missing_info = []

            for part, req_count in requirements.items():
                actual = counts.get(part, 0)
                if actual != req_count:
                    all_ok = False
                    diff = req_count - actual
                    if diff > 0:
                        missing_info.append(self.localize_issue("missing", diff, part))
                    else:
                        missing_info.append(self.localize_issue("extra", diff, part))
            
            if all_ok:
                self.status_var.set("Status: PASS (Image Mode)")
                self._clear_missing_parts()  # Clear parts status for PASS
                return self.draw_overlay(image, "green", "PASS ✓"), "green", "PASS"
            else:
                self.status_var.set(f"Status: FAIL (Image Mode)")
                # Set parts status with missing/extra info (show first 3 issues max)
                parts_status = ", ".join(missing_info[:3])
                if len(missing_info) > 3:
                    parts_status += "..."
                self._set_missing_parts(parts_status)
                return self.draw_overlay(image, "red", f"FAIL: {', '.join(missing_info[:2])}"), "red", "FAIL"

        # --- VIDEO MODE: Use time-based state machine ---
        
        # --- STATE MACHINE LOGIC ---
        
        # STANDBY: Waiting for product
        # STANDBY: Waiting for product
        if self.assembly_state == "STANDBY":
            if self.awaiting_product_exit:
                if product_present:
                    self.status_var.set("Status: WAITING FOR PRODUCT TO LEAVE")
                    self.barcode_status_var.set("Remove previous product from camera")
                    return self.draw_overlay(image, "yellow", "REMOVE PRODUCT"), "orange", "WAIT_EXIT"
                if current_time - self.last_product_seen_time > self.product_detection_threshold.get():
                    self.awaiting_product_exit = False
                    self.last_product_exit_time = current_time
                    self.awaiting_next_product_entry = True
            if self.awaiting_next_product_entry and not product_present:
                self.status_var.set("Status: WAITING FOR NEXT PRODUCT")
                self.barcode_status_var.set(UI_TEXTS[self.language_var.get()]["waiting_for_next"])
                self._play_waiting_once("wait_next")
                return self.draw_overlay(image, "yellow", "WAIT NEXT"), "orange", "WAIT_NEXT"
            if product_present:
                if self.trigger_gate_required and not self.trigger_active:
                    self.status_var.set("Status: WAITING FOR TRIGGER")
                    self.barcode_status_var.set("Product in ROI without trigger: ignored")
                    return self.draw_overlay(image, "yellow", "WAIT TRIGGER"), "orange", "WAIT_TRIGGER"
                if self.awaiting_next_product_entry:
                    self.awaiting_next_product_entry = False
                # FIRST AND MOST IMPORTANT: If we have a current product that failed, 
                # ALWAYS continue with that same product
                if self.current_product_under_camera:
                    
                    # Find this barcode in the queue
                    for item in self.barcode_queue.get_queue():
                        if item["barcode"] == self.current_product_under_camera:
                            # If this product hasn't passed yet (status is not "processed")
                            if item.get("qa_result") != "PASS":
                                # Keep processing the SAME product
                                self.barcode_queue.mark_as_processing(self.current_product_under_camera)
                                self.assembly_state = "PROCESSING"
                                
                                # Initialize processing timers
                                self.processing_start_time = current_time
                                self.last_stable_result = None
                                self.result_start_time = current_time
                                
                                self._waiting_audio_key = None
                                self.status_var.set(f"RE-INSPECTING: {self.current_product_under_camera}")
                                self.barcode_status_var.set(f"Processing: {self.current_product_under_camera}")
                                print(f"[ASSEMBLY] Re-inspecting: {self.current_product_under_camera}")
                                
                                # Return early, don't get next barcode
                                return self.draw_overlay(image, "yellow", "RE-INSPECTING"), "yellow", "RE_INSPECTING"
                            break
                
                # ONLY if current product has passed, get the next pending barcode
                next_barcode = self.barcode_queue.get_next_to_process()
                if next_barcode:
                    self.current_product_under_camera = next_barcode['barcode']
                    barcode_model = (next_barcode.get("model_name") or "").strip()
                    if barcode_model:
                        self._set_active_model(barcode_model, source="queue")
                    self.barcode_queue.mark_as_processing(self.current_product_under_camera)
                    self.assembly_state = "PROCESSING"
                    
                    # Initialize processing timers
                    self.processing_start_time = current_time
                    self.last_stable_result = None
                    self.result_start_time = current_time
                    
                    self._waiting_audio_key = None
                    self.status_var.set(f"PROCESSING: {self.current_product_under_camera}")
                    self.barcode_status_var.set(f"Processing: {self.current_product_under_camera}")
                    print(f"[ASSEMBLY] Started processing: {self.current_product_under_camera}")
                else:
                    self.status_var.set("Status: NO PENDING PRODUCTS")
                    self._play_waiting_once("no_pending")
                    return self.draw_overlay(image, "yellow", "NO PENDING"), "orange", "NO_PENDING"
            else:
                self.status_var.set("Status: STANDBY")
                self._clear_missing_parts()  # NEW: Clear parts status
                return self.draw_overlay(image, "yellow", "STANDBY"), "orange", "STANDBY"
                
        # PROCESSING: Product is being inspected
        elif self.assembly_state == "PROCESSING":
            # Check if product has left
            if not product_present:
                time_since_seen = current_time - self.last_product_seen_time
                if time_since_seen > self.product_exit_hold_time.get():  # Product gone for hold time
                    # Check if current product has failed
                    current_item = None
                    for item in self.barcode_queue.get_queue():

                        if item["barcode"] == self.current_product_under_camera:
                            current_item = item
                            break
                    
                    # If current product has FAILED, don't clear it - keep it for re-inspection
                    if current_item and current_item.get("qa_result") == "FAIL":
                        # Keep current_product_under_camera, just go to STANDBY
                        self.assembly_state = "STANDBY"
                        self.status_var.set(f"WAITING FOR FAILED: {self.current_product_under_camera}")
                        self.barcode_status_var.set(f"Fix and replace: {self.current_product_under_camera}")
                        self._clear_missing_parts()  # NEW: Clear parts status
                    else:
                        # For passed or no-result products, clear and move on
                        self.assembly_state = "STANDBY"
                        self.current_product_under_camera = None
                        self.status_var.set("Status: PRODUCT REMOVED")
                        self.barcode_status_var.set("Product removed")
                        self._clear_missing_parts()  # NEW: Clear parts status
            
            # Run QA check
            counts = Counter(detections_class_names)
            all_ok = True
            missing_info = []


            for part, req_count in requirements.items():
                actual = counts.get(part, 0)
                if actual != req_count:
                    all_ok = False
                    diff = req_count - actual
                    if diff > 0:
                        missing_info.append(self.localize_issue("missing", diff, part))
                    else:
                        missing_info.append(self.localize_issue("extra", diff, part))
            
                        # NEW: Update parts status based on current check
                # NEW: Update parts status based on current check
                if missing_info:
                    # Show ALL missing/extra parts, each on a new line
                    parts_status = "\n".join(missing_info)
                    self._set_missing_parts(parts_status)
                else:
                    self._clear_missing_parts()

                    
            # Determine current result
            current_result = "PASS" if all_ok else "FAIL"
            processing_time = current_time - self.processing_start_time
            
            # Check if result has changed
            if current_result != getattr(self, 'last_stable_result', None):
                self.last_stable_result = current_result
                self.result_start_time = current_time
                print(f"[ASSEMBLY] Result changed to: {current_result}")
            
            # Calculate how long we've had stable result␊
            stable_result_time = current_time - self.result_start_time
            
            # Need stable time to make decision
            # In the PROCESSING state section of run_qa_check(), replace:
            if stable_result_time >= self.stable_result_time.get():
                if current_result == "PASS":
                    # Product PASSED QA after possibly failing before
                    # Save a clean copy (no ROI/overlay) when available
                    img_to_save = (raw_frame.copy() if raw_frame is not None else image.copy())
                    image_saved = self.save_product_image(
                        self.current_product_under_camera,
                        img_to_save,
                        "PASS"
                    )
                    # Mark as processed with PASS (this will overwrite previous FAIL)
                    self.barcode_queue.mark_as_processed(
                        self.current_product_under_camera, 
                        "PASS", 
                        image_saved
                    )
                    self.append_result_to_excel(self.current_product_under_camera)
                    self.assembly_state = "PASS"
                    self.pass_start_time = current_time
                    
                    self.status_var.set(f"PASS: {self.current_product_under_camera}")
                    self.barcode_status_var.set(f"PASSED: {self.current_product_under_camera}")
                    self._clear_missing_parts()  # NEW: Clear parts status when product passes
                    self.show_gui_message(f"✅ Product {self.current_product_under_camera} PASSED QA", "success")
                    self._play_accept_once(self.current_product_under_camera)
                    print(f"[ASSEMBLY] Product PASSED after {processing_time:.1f}s")
                    self.awaiting_product_exit = True
                    self.awaiting_next_product_entry = False
                    
                    # FORCE UPDATE BARCODE DISPLAY IMMEDIATELY
                    self.root.after(500, self.update_barcode_display)
                    
                    return self.draw_overlay(image, "green", "PASS ✓"), "green", "PASS"
                
                else:
                    # Product FAILED QA
                    self.assembly_state = "FAIL"
                    self.fail_start_time = current_time
                    self.fail_lock = True
                    
                    # SAVE FAILED IMAGE AND UPDATE QUEUE
                    # Save a clean copy (no ROI/overlay) when available
                    img_to_save = (raw_frame.copy() if raw_frame is not None else image.copy())
                    image_saved = self.save_product_image(
                        self.current_product_under_camera,
                        img_to_save,
                        "FAIL"
                    )
                    self.barcode_queue.mark_as_processed(
                        self.current_product_under_camera,
                        "FAIL",
                        image_saved
                    )
                    self.append_result_to_excel(self.current_product_under_camera)
                    
                    self.status_var.set(f"FAILED: {self.current_product_under_camera}")
                    self.barcode_status_var.set(f"FAILED: {self.current_product_under_camera}")
                    # Parts status is already set above from missing_info
                    
                    # Show failure message in GUI instead of pop-up
                    failure_message = f"❌ Product {self.current_product_under_camera} FAILED QA!\n"

                    failure_message += f"Issues: {', '.join(missing_info[:3])}"
                    self.show_gui_message(failure_message, "error")
                    self._play_reject_once(self.current_product_under_camera, missing_info)
                    
                    print(f"[ASSEMBLY] Product FAILED after {processing_time:.1f}s")
                    
                    # FORCE UPDATE BARCODE DISPLAY IMMEDIATELY
                    self.root.after(100, self.update_barcode_display)
                    
                    return self.draw_overlay(image, "red", "FAIL ✗"), "red", "FAIL"
            
            # Still processing, show progress
            stable_target = max(self.stable_result_time.get(), 0.1)
            progress_percent = min(int((stable_result_time / stable_target) * 100), 100)
            status_text = f"{current_result} {progress_percent}% ({processing_time:.1f}s)"
            color = "green" if all_ok else "red"
            
            self.barcode_status_var.set(f"Processing: {self.current_product_under_camera} ({stable_result_time:.1f}s stable)")
            return self.draw_overlay(image, color, status_text), color, f"{current_result}_CHECKING"
        
        # PASS: Product passed, waiting for removal
        elif self.assembly_state == "PASS":
            # Check if product has left
            if not product_present:
                time_since_seen = current_time - self.last_product_seen_time
                if time_since_seen > self.product_exit_hold_time.get():
                    # ONLY clear current_product_under_camera if it's NOT a failed product
                    current_item = None
                    for item in self.barcode_queue.get_queue():
                        if item["barcode"] == self.current_product_under_camera:
                            current_item = item
                            break

                    if current_item and current_item.get("qa_result") == "FAIL":
                        self.assembly_state = "STANDBY"
                        self.status_var.set("Status: WAITING FOR FAILED PRODUCT")
                        self.barcode_status_var.set(f"Waiting for failed product: {self.current_product_under_camera}")
                        print(f"[ASSEMBLY] Waiting for failed product to return: {self.current_product_under_camera}")
                    else:
                        self.assembly_state = "STANDBY"
                        self.current_product_under_camera = None
                        self.status_var.set("Status: PRODUCT REMOVED")
                        self.barcode_status_var.set("Product removed")
                        print("[ASSEMBLY] Product removed during processing")
                    self._clear_missing_parts()
                    self.trigger_active = False
                    self.trigger_armed_side = None
                    self.awaiting_product_exit = False
                    self.awaiting_next_product_entry = True
                    self.last_product_exit_time = current_time
                    self._play_waiting_once("removed")
                    return self.draw_overlay(image, "yellow", "REMOVED"), "orange", "REMOVED"
                status_text = f"PASS ✓ (remove product)"
                return self.draw_overlay(image, "green", status_text), "green", "PASS_WAITING_EXIT"
            
            # Still showing PASS
            pass_time = current_time - getattr(self, 'pass_start_time', current_time)
            status_text = f"PASS ✓ ({pass_time:.1f}s)"
            return self.draw_overlay(image, "green", status_text), "green", "PASS_WAITING"
        
        # FAIL: Line stopped, waiting for reset
        elif self.assembly_state == "FAIL":
            # Check for auto-reset after 30 seconds
            fail_time = current_time - getattr(self, 'fail_start_time', current_time)
            auto_reset_time = self.auto_reset_time.get()
            
            if fail_time > auto_reset_time:
                # Auto-reset after timeout
                self.auto_reset_assembly_line()
                status_text = f"AUTO-RESET ({fail_time:.1f}s)"
                return self.draw_overlay(image, "yellow", status_text), "yellow", "AUTO_RESET"
            
            # Show countdown to auto-reset
            time_left = max(0, auto_reset_time - fail_time)
            status_text = f"LINE STOPPED\nAuto-reset in {time_left:.0f}s"
            return self.draw_overlay(image, "red", status_text), "red", "FAIL_BLOCKED"
        
        # Default fallback
        return self.draw_overlay(image, "gray", "ERROR"), "gray", "UNKNOWN"
    
    def auto_reset_assembly_line(self):
        """Auto-reset after timeout (called from run_qa_check)"""
        if self.assembly_state == "FAIL":
            print(f"[ASSEMBLY] Auto-reset triggered for {self.current_product_under_camera}")
            
            # Reset timers
            current_time = time.time()
            self.processing_start_time = current_time
            self.result_start_time = current_time
            self.last_stable_result = None
            
            # CRITICAL FIX: Go back to PROCESSING state BUT keep the SAME product
            self.assembly_state = "PROCESSING"
            self.fail_lock = False
            
            # DO NOT clear current_product_under_camera - keep it the same
            # The product is still under camera (or should be placed back)
            
            # Reset the product presence timer to avoid "product removed" detection
            self.last_product_seen_time = current_time
            
            # Show message in GUI
            self.show_gui_message(
                f"🔄 Auto-reset after timeout. Product {self.current_product_under_camera} still needs inspection.\n"
                "Please fix the accessories and place the SAME product under camera.",
                "warning"
            )
            
            self.status_var.set(f"AUTO-RESET: {self.current_product_under_camera}")
            self.barcode_status_var.set(f"Re-inspecting: {self.current_product_under_camera}")

    def draw_overlay(self, image, color_name, text):
        """Draws the traffic light circle and text on the OpenCV image."""
        h, w = image.shape[:2]
        
        colors = {
            "green": (0, 255, 0),
            "red": (0, 0, 255),
            "yellow": (0, 255, 255),
            "gray": (128, 128, 128)
        }
        c = colors.get(color_name, (255, 255, 255))

        # Draw Circle (Traffic Light)
        radius = min(30, h // 20, w // 20)
        center = (radius + 10, radius + 10)
        cv2.circle(image, center, radius, c, -1)
        cv2.circle(image, center, radius, (255, 255, 255), 2)

        # Draw Text Overlay
        text_y = center[1] + radius + 30
        cv2.rectangle(image, (10, text_y - 25), (w - 10, text_y + 25), (0, 0, 0), -1)
        
        font_scale = 0.7 if w < 800 else 1.0
        cv2.putText(image, f"Model: {self.current_target_model_name.get()}", (20, text_y), 
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale * 0.7, (200, 200, 200), 2)
        
        cv2.putText(image, text, (20, text_y + int(30*font_scale)), 
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, c, 2)
        
        return image

    def _get_roi_bounds(self, frame):
        """Clamp ROI bounds to the current frame size."""
        h, w = frame.shape[:2]
        x = max(0, min(self.roi_x.get(), w - 1))
        y = max(0, min(self.roi_y.get(), h - 1))
        roi_w = max(1, min(self.roi_w.get(), w - x))
        roi_h = max(1, min(self.roi_h.get(), h - y))

        if (x, y, roi_w, roi_h) != (self.roi_x.get(), self.roi_y.get(), self.roi_w.get(), self.roi_h.get()):
            self.roi_x.set(x)
            self.roi_y.set(y)
            self.roi_w.set(roi_w)
            self.roi_h.set(roi_h)

        return x, y, roi_w, roi_h


    def _get_trigger_zones(self, roi_x, roi_y, roi_w, roi_h):
        margin = max(2, min(int(self.trigger_margin.get()), roi_w // 2, roi_h // 2))
        zones = {}
        if self.trigger_left_enabled.get():
            zones["left"] = (roi_x, roi_y, margin, roi_h)
        if self.trigger_right_enabled.get():
            zones["right"] = (roi_x + roi_w - margin, roi_y, margin, roi_h)
        if self.trigger_up_enabled.get():
            zones["up"] = (roi_x, roi_y, roi_w, margin)
        if self.trigger_down_enabled.get():
            zones["down"] = (roi_x, roi_y + roi_h - margin, roi_w, margin)
        return zones

    def _evaluate_trigger(self, frame, roi_bounds):
        roi_x, roi_y, roi_w, roi_h = roi_bounds
        zones = self._get_trigger_zones(roi_x, roi_y, roi_w, roi_h)
        motion_masks = {}
        fired_side = None

        if not zones:
            self.trigger_motion_frames = 0
            self.prev_trigger_gray = None
            return False, zones, motion_masks, fired_side

        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        if self.prev_trigger_gray is None or self.prev_trigger_gray.shape != gray.shape:
            self.prev_trigger_gray = gray
            return False, zones, motion_masks, fired_side

        now = time.time()
        if now - self.last_trigger_time < max(0.2, float(self.trigger_cooldown_seconds.get())):
            self.prev_trigger_gray = gray
            return False, zones, motion_masks, fired_side

        pixel_threshold = max(1, int(self.trigger_motion_threshold_pixels.get()))
        percent_threshold = max(0.01, float(self.trigger_motion_threshold_percent.get()))

        for side, (x, y, w, h) in zones.items():
            prev_crop = self.prev_trigger_gray[y:y + h, x:x + w]
            curr_crop = gray[y:y + h, x:x + w]
            diff = cv2.absdiff(curr_crop, prev_crop)
            _, mask = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
            changed_pixels = int(cv2.countNonZero(mask))
            area = max(1, w * h)
            changed_percent = (changed_pixels / area) * 100.0
            motion_masks[side] = mask
            if changed_pixels >= pixel_threshold and changed_percent >= percent_threshold:
                fired_side = side
                break

        self.prev_trigger_gray = gray
        if fired_side:
            self.trigger_motion_frames += 1
            if self.trigger_motion_frames >= max(1, int(self.trigger_min_frames.get())):
                self.trigger_motion_frames = 0
                self.last_trigger_time = now
                return True, zones, motion_masks, fired_side
        else:
            self.trigger_motion_frames = 0

        return False, zones, motion_masks, fired_side

    def _draw_roi_trigger_overlay(self, frame, roi_bounds, zones, motion_masks, active_side=None):
        roi_x, roi_y, roi_w, roi_h = roi_bounds
        cv2.rectangle(frame, (roi_x, roi_y), (roi_x + roi_w, roi_y + roi_h), (255, 0, 0), 2)

        for side, (x, y, w, h) in zones.items():
            cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), 2)
            if active_side == side:
                cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 255), -1)
                mask = motion_masks.get(side)
                if mask is not None and mask.size > 0:
                    red_layer = frame[y:y + h, x:x + w]
                    red_layer[mask > 0] = (0, 0, 255)

    def open_roi_settings(self):
        """Open ROI + trigger settings window for video mode."""
        window = tk.Toplevel(self.root)
        lang = self.language_var.get()
        window.title(UI_TEXTS[lang]["roi_title"])
        window.geometry("420x520")

        tk.Checkbutton(window, text=UI_TEXTS[lang]["enable_roi_video"], variable=self.roi_enabled).pack(anchor="w", padx=10, pady=5)

        form = tk.Frame(window)
        form.pack(fill=tk.X, padx=10, pady=5)

        tk.Label(form, text=UI_TEXTS[lang]["x_label"]).grid(row=0, column=0, sticky="w")
        tk.Spinbox(form, from_=0, to=5000, textvariable=self.roi_x, width=8).grid(row=0, column=1, sticky="w")

        tk.Label(form, text=UI_TEXTS[lang]["y_label"]).grid(row=1, column=0, sticky="w")
        tk.Spinbox(form, from_=0, to=5000, textvariable=self.roi_y, width=8).grid(row=1, column=1, sticky="w")

        tk.Label(form, text=UI_TEXTS[lang]["width_label"]).grid(row=2, column=0, sticky="w")
        tk.Spinbox(form, from_=1, to=5000, textvariable=self.roi_w, width=8).grid(row=2, column=1, sticky="w")

        tk.Label(form, text=UI_TEXTS[lang]["height_label"]).grid(row=3, column=0, sticky="w")
        tk.Spinbox(form, from_=1, to=5000, textvariable=self.roi_h, width=8).grid(row=3, column=1, sticky="w")

        trigger = tk.LabelFrame(window, text=UI_TEXTS[lang]["trigger_gate"])
        trigger.pack(fill=tk.X, padx=10, pady=8)

        tk.Label(trigger, text=UI_TEXTS[lang]["trigger_strip_width"]).grid(row=0, column=0, sticky="w")
        tk.Spinbox(trigger, from_=5, to=250, textvariable=self.trigger_margin, width=8).grid(row=0, column=1, sticky="w")

        tk.Checkbutton(trigger, text=UI_TEXTS[lang]["left"], variable=self.trigger_left_enabled).grid(row=1, column=0, sticky="w")
        tk.Checkbutton(trigger, text=UI_TEXTS[lang]["right"], variable=self.trigger_right_enabled).grid(row=1, column=1, sticky="w")
        tk.Checkbutton(trigger, text=UI_TEXTS[lang]["up"], variable=self.trigger_up_enabled).grid(row=2, column=0, sticky="w")
        tk.Checkbutton(trigger, text=UI_TEXTS[lang]["down"], variable=self.trigger_down_enabled).grid(row=2, column=1, sticky="w")

        tk.Label(trigger, text=UI_TEXTS[lang]["motion_threshold_pixels"]).grid(row=3, column=0, sticky="w")
        tk.Spinbox(trigger, from_=10, to=100000, increment=10, textvariable=self.trigger_motion_threshold_pixels, width=8).grid(row=3, column=1, sticky="w")

        tk.Label(trigger, text=UI_TEXTS[lang]["motion_threshold_percent"]).grid(row=4, column=0, sticky="w")
        tk.Spinbox(trigger, from_=0.1, to=100.0, increment=0.1, textvariable=self.trigger_motion_threshold_percent, width=8).grid(row=4, column=1, sticky="w")

        tk.Label(trigger, text=UI_TEXTS[lang]["required_motion_frames"]).grid(row=5, column=0, sticky="w")
        tk.Spinbox(trigger, from_=1, to=30, textvariable=self.trigger_min_frames, width=8).grid(row=5, column=1, sticky="w")

        tk.Label(trigger, text=UI_TEXTS[lang]["trigger_cooldown"]).grid(row=6, column=0, sticky="w")
        tk.Spinbox(trigger, from_=0.2, to=10.0, increment=0.1, textvariable=self.trigger_cooldown_seconds, width=8).grid(row=6, column=1, sticky="w")

        def set_full_frame():
            self.roi_x.set(0)
            self.roi_y.set(0)
            self.roi_w.set(640)
            self.roi_h.set(480)
            self.roi_enabled.set(False)

        tk.Button(window, text=UI_TEXTS[lang]["use_full_frame"], command=set_full_frame).pack(pady=10)

    def open_timing_settings(self):
        """Open timing settings window."""
        window = tk.Toplevel(self.root)
        lang = self.language_var.get()
        window.title(UI_TEXTS[lang]["timing_settings"])
        window.geometry("320x260")

        form = tk.Frame(window)
        form.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        tk.Label(form, text="Product exit threshold (s):").grid(row=0, column=0, sticky="w")
        tk.Spinbox(form, from_=0.1, to=10.0, increment=0.1, textvariable=self.product_detection_threshold, width=8).grid(row=0, column=1)

        tk.Label(form, text="Exit hold time (s):").grid(row=1, column=0, sticky="w")
        tk.Spinbox(form, from_=0.1, to=10.0, increment=0.1, textvariable=self.product_exit_hold_time, width=8).grid(row=1, column=1)

        tk.Label(form, text="Stable result time (s):").grid(row=2, column=0, sticky="w")
        tk.Spinbox(form, from_=0.1, to=10.0, increment=0.1, textvariable=self.stable_result_time, width=8).grid(row=2, column=1)

        tk.Label(form, text="Auto-reset time (s):").grid(row=3, column=0, sticky="w")
        tk.Spinbox(form, from_=1, to=60, increment=1, textvariable=self.auto_reset_time, width=8).grid(row=3, column=1)

        tk.Label(form, text="Changes apply immediately.", fg="gray").grid(row=4, column=0, columnspan=2, pady=10)

    # ---------------- Model Editor Window ----------------
    def open_model_editor(self):
        editor = tk.Toplevel(self.root)
        editor.title("Gas Cooker Model Editor")
        editor.geometry("400x600")

        tk.Label(editor, text="Model Name:").pack(pady=5)
        name_var = tk.StringVar()
        name_entry = tk.Entry(editor, textvariable=name_var)
        name_entry.pack(pady=5)

        spins = {}
        frame = tk.Frame(editor)
        frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)

        for i, label in enumerate(PART_LABELS):
            row = tk.Frame(frame)
            row.pack(fill=tk.X, pady=2)
            tk.Label(row, text=self.localize_part(label), width=25, anchor="w").pack(side=tk.LEFT)
            s = tk.Spinbox(row, from_=0, to=10, width=5)
            s.pack(side=tk.RIGHT)
            s.delete(0, "end")
            s.insert(0, 0)
            spins[label] = s

        def load_existing():
            m_name = name_var.get()
            if m_name in self.known_models:
                data = self.known_models[m_name]
                for k, v in data.items():
                    if k in spins:
                        spins[k].delete(0, "end")
                        spins[k].insert(0, v)
                messagebox.showinfo("Loaded", f"Loaded counts for {m_name}")
            else:
                messagebox.showwarning("Not Found", "Model name not found in memory.")

        def save_model():
            m_name = name_var.get().strip()
            if not m_name:
                messagebox.showerror("Error", "Please enter a model name.")
                return
            
            new_data = {}
            for label, widget in spins.items():
                try:
                    new_data[label] = int(widget.get())
                except:
                    new_data[label] = 0
            
            self.known_models[m_name] = new_data
            self.save_qa_models()
            self.update_combo_values()
            self.current_target_model_name.set(m_name)
            messagebox.showinfo("Success", f"Saved model '{m_name}'")
            editor.destroy()

        btn_frame = tk.Frame(editor)
        btn_frame.pack(side=tk.BOTTOM, fill=tk.X, pady=10)
        tk.Button(btn_frame, text="Load Existing Counts", command=load_existing).pack(side=tk.LEFT, padx=10)
        tk.Button(btn_frame, text="Save Model", command=save_model, bg="#ddffdd").pack(side=tk.RIGHT, padx=10)

    # ---------------- Standard YOLO Functions ----------------
    def choose_model_file(self):
        path = filedialog.askopenfilename(
            title="Select YOLO model",
            filetypes=[("Model", "*.pt *.onnx *.engine *.tflite *.torchscript"), ("All", "*.*")]
        )
        if path:
            self.model_path = path
            self.show_gui_message(f"📁 Model selected: {os.path.basename(path)}", "info")

    def load_model(self):
        if YOLO is None:
            self.show_gui_message("❌ Ultralytics not installed. Please install with: pip install ultralytics", "error")
            return
        try:
            self._refresh_backend()
            self.model = self.inference_backend.load_model(YOLO, self.model_path)
            self.device_label.config(text=self.device_label_text)
            self.webcam_btn.config(state=tk.NORMAL)
            self.pic_btn.config(state=tk.NORMAL)
            self.save_btn.config(state=tk.NORMAL)
            self.show_gui_message(f"✅ YOLO Model Loaded Successfully ({self.inference_backend.mode.upper()})", "success")
        except Exception as e:
            self.show_gui_message(f"❌ Error loading model: {str(e)[:50]}...", "error")

    def start_webcam_mode(self):
        if not self.model: 
            self.show_gui_message("⚠️ Please load YOLO model first", "warning")
            return
        if self.worker_running: return
        
        # CRITICAL: Reset image mode and clear image files
        self.in_image_mode = False  # Switch to camera mode
        self.image_files = []  # Clear image files list
        
        # Also disable image navigation buttons
        self.prev_btn.config(state=tk.DISABLED)
        self.next_btn.config(state=tk.DISABLED)
        
        print("[MODE] Switched from image mode to camera mode")
        
        # self.cap = self.inference_backend.open_capture(0)
        self.cap = self.inference_backend.open_capture("rtsp://mostafavi:Most%40favi1127@10.4.44.66")
        if not self.cap.isOpened():
            self.show_gui_message("❌ No Webcam found", "error")
            return
        self.worker_running = True
        self.webcam_btn.config(state=tk.DISABLED)
        self.stop_btn.config(state=tk.NORMAL)
        self.show_gui_message("📹 Webcam started - Assembly line ACTIVE", "info")
        threading.Thread(target=self._webcam_worker, daemon=True).start()

    def stop_webcam(self):
        self.worker_running = False
        self.stop_btn.config(state=tk.DISABLED)
        self.webcam_btn.config(state=tk.NORMAL)
        
        # Also reset image mode flag if it was set
        if hasattr(self, 'in_image_mode'):
            self.in_image_mode = False
        
        self.show_gui_message("⏹️ Webcam stopped", "info")

    def _webcam_worker(self):
        frame_count = 0
        fps_t0 = time.time()
        proc_frames = 0

        while self.worker_running and self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break

            frame_count += 1
            if frame_count % max(1, self.frame_skip.get()) != 0:
                time.sleep(0.001)
                continue

            try:
                annotated = frame.copy()
                detected_names = []

                roi_mode_active = bool(self.roi_enabled.get())
                self.trigger_gate_required = roi_mode_active

                if roi_mode_active:
                    roi_bounds = self._get_roi_bounds(frame)
                    fired, zones, motion_masks, fired_side = self._evaluate_trigger(frame, roi_bounds)

                    if fired and not self.trigger_active:
                        # Arm trigger only once per product entry. If already armed,
                        # ignore subsequent trigger events until it's cleared when
                        # the product is removed.
                        self.trigger_active = True
                        self.trigger_armed_side = fired_side
                        # Play sound only if we are waiting for a new product
                        if self.assembly_state == "STANDBY":
                            self.sound_manager.play_product_enter()

                    self._draw_roi_trigger_overlay(annotated, roi_bounds, zones, motion_masks, active_side=self.trigger_armed_side)

                    allow_inference = self.trigger_active or self.assembly_state in {"PROCESSING", "PASS", "FAIL"}
                    if allow_inference:
                        x, y, roi_w, roi_h = roi_bounds
                        roi_frame = frame[y:y + roi_h, x:x + roi_w]
                        results = self.inference_backend.infer_if_triggered(
                            roi_frame,
                            triggered=True,
                            conf=self.conf_thres.get(),
                            imgsz=self.imgsz.get(),
                            verbose=False,
                        )
                        if results:
                            res = results[0]
                            detected_indices = res.boxes.cls.cpu().numpy().astype(int)
                            detected_names = [res.names[i] for i in detected_indices]
                            annotated_roi = res.plot()
                            annotated[y:y + roi_h, x:x + roi_w] = annotated_roi
                            self._draw_roi_trigger_overlay(annotated, roi_bounds, zones, motion_masks, active_side=self.trigger_armed_side)
                    else:
                        self.status_var.set("Status: WAITING FOR TRIGGER")
                else:
                    self.trigger_active = False
                    self.trigger_armed_side = None
                    self.prev_trigger_gray = None
                    results = self.inference_backend.infer(frame, conf=self.conf_thres.get(), imgsz=self.imgsz.get(), verbose=False)
                    res = results[0]
                    detected_indices = res.boxes.cls.cpu().numpy().astype(int)
                    detected_names = [res.names[i] for i in detected_indices]
                    annotated = res.plot()

                # Pass the original (raw) frame so saved images don't include ROI overlays
                final_img, gui_color, qa_result = self.run_qa_check(detected_names, annotated, raw_frame=frame)

                if qa_result == "PASS":
                    pass

                if self.frame_queue.full():
                    try:
                        self.frame_queue.get_nowait()
                    except Empty:
                        pass

                self.frame_queue.put((final_img, gui_color))

                proc_frames += 1
                if time.time() - fps_t0 >= 1.0:
                    fps = proc_frames / (time.time() - fps_t0)
                    self.fps_var.set(f"FPS: {fps:.1f}")
                    fps_t0 = time.time()
                    proc_frames = 0

            except Exception as e:
                print(f"Webcam worker error: {e}")

        if self.cap:
            self.cap.release()
        self.worker_running = False

    def open_picture_mode(self):
        # Set image mode flag
        self.in_image_mode = True
        
        choice = messagebox.askyesno("Select Source", "Do you want to load an entire folder?\n(Yes = Folder, No = Specific Files)")
        
        if choice:
            folder = filedialog.askdirectory(title="Select Image Folder")
            if not folder: 
                self.in_image_mode = False
                return
            exts = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
            self.image_files = [os.path.join(folder, f) for f in sorted(os.listdir(folder)) if f.lower().endswith(exts)]
        else:
            files = filedialog.askopenfilenames(title="Select Images", filetypes=[("Images", "*.jpg *.jpeg *.png *.bmp *.webp")])
            if not files: 
                self.in_image_mode = False
                return
            self.image_files = list(files)
        
        if not self.image_files:
            messagebox.showwarning("No Images", "No valid images found.")
            self.in_image_mode = False
            return

        self.img_index = 0
        self.prev_btn.config(state=tk.NORMAL)
        self.next_btn.config(state=tk.NORMAL)
        
        self.show_image(0)
        self.root.focus_set()

    def show_image(self, idx):
        if not self.image_files: return
        path = self.image_files[idx]
        img = cv2.imread(path)
        if img is None: return

        try:
            results = self.inference_backend.infer(img, conf=self.conf_thres.get(), imgsz=self.imgsz.get(), verbose=False)
            res = results[0]
            
            detected_indices = res.boxes.cls.cpu().numpy().astype(int)
            detected_names = [res.names[i] for i in detected_indices]
            
            annotated = res.plot()
            # Pass original image so saved files don't contain ROI/overlay annotations
            final_img, gui_color, qa_result = self.run_qa_check(detected_names, annotated, raw_frame=img)
            
            self.status_label.config(fg=gui_color)
            self.current_annotated = final_img
            self._update_canvas(final_img)
        except Exception as e:
            print(f"Error showing image: {e}")

    def prev_image(self):
        if self.image_files:
            self.img_index = (self.img_index - 1) % len(self.image_files)
            self.show_image(self.img_index)

    def next_image(self):
        if self.image_files:
            self.img_index = (self.img_index + 1) % len(self.image_files)
            self.show_image(self.img_index)

    def _poll_queue(self):
        try:
            while True:
                data = self.frame_queue.get_nowait()
                if isinstance(data, tuple):
                    frame, color = data
                    self._update_canvas(frame)
                    self.status_label.config(fg=color)
                else:
                    self._update_canvas(data)
        except Empty:
            pass
        self.root.after(30, self._poll_queue)

    def _update_canvas(self, bgr_img):
        try:
            if self.cuda_video_available:
                gpu_mat = cv2.cuda_GpuMat()
                gpu_mat.upload(bgr_img)
                gpu_rgb = cv2.cuda.cvtColor(gpu_mat, cv2.COLOR_BGR2RGB)
                rgb = gpu_rgb.download()
            else:
                rgb = cv2.cvtColor(bgr_img, cv2.COLOR_BGR2RGB)
            pil = Image.fromarray(rgb)
            
            # Get canvas size but with reasonable max bounds
            max_width = 800  # Maximum width for display
            max_height = 600  # Maximum height for display
            
            # Calculate aspect ratio
            img_width, img_height = pil.size
            img_aspect = img_width / img_height
            
            # Resize to fit within max bounds while keeping aspect ratio
            if img_width > max_width or img_height > max_height:
                if img_aspect > 1:  # Landscape
                    new_width = max_width
                    new_height = int(max_width / img_aspect)
                else:  # Portrait
                    new_height = max_height
                    new_width = int(max_height * img_aspect)
            else:
                new_width, new_height = img_width, img_height
            
            # Resize
            pil = pil.resize((new_width, new_height), RESAMPLE)
            
            # Create PhotoImage
            imgtk = ImageTk.PhotoImage(image=pil)
            self.canvas.imgtk = imgtk
            self.canvas.config(image=imgtk)
            
        except Exception as e:
            print(f"Error updating canvas: {e}")
                

    def save_current(self):
        if self.current_annotated is None: 
            self.show_gui_message("⚠️ No image to save", "warning")
            return
        ts = time.strftime("%Y%m%d_%H%M%S")
        path = os.path.join(OUTPUT_DIR, f"QA_Result_{ts}.jpg")
        cv2.imwrite(path, self.current_annotated)
        self.show_gui_message(f"✅ Snapshot saved to {os.path.basename(path)}", "success")

def main():
    root = tk.Tk()
    app = YOLOGUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
