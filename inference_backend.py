import os
import subprocess

import cv2

try:
    import torch
except Exception:
    torch = None

try:
    import PyNvCodec as nvc  # type: ignore
except Exception:
    nvc = None


class InferenceBackend:
    """Hardware abstraction for model loading and gated inference execution."""

    def __init__(self, mode="cpu"):
        self.requested_mode = (mode or "cpu").lower()
        self.mode = "cpu"
        self.model = None
        self.nvdec_available = nvc is not None
        self.cuda_available = self._has_nvidia()

        if self.requested_mode == "nvidia" and self.cuda_available:
            self.mode = "nvidia"

    def _has_nvidia(self):
        if torch is not None:
            try:
                if torch.cuda.is_available():
                    return True
            except Exception:
                pass

        try:
            proc = subprocess.run(
                ["nvidia-smi", "-L"],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=2,
                check=False,
            )
            return proc.returncode == 0 and bool(proc.stdout.strip())
        except Exception:
            return False

    def load_model(self, yolo_cls, model_path):
        self.model = yolo_cls(model_path)
        return self.model

    def infer(self, frame, conf=0.55, imgsz=640, verbose=False):
        if self.model is None:
            raise RuntimeError("Model is not loaded")
        device_arg = 0 if self.mode == "nvidia" else "cpu"
        return self.model.predict(frame, conf=conf, imgsz=imgsz, device=device_arg, verbose=verbose)

    def infer_if_triggered(self, frame, triggered=False, conf=0.55, imgsz=640, verbose=False):
        """Run inference only when trigger gating is active."""
        if not triggered:
            return None
        return self.infer(frame, conf=conf, imgsz=imgsz, verbose=verbose)

    def open_capture(self, camera_index=0):
        """Open a cv2.VideoCapture for either an integer device index or a string source (RTSP/file).

        On Windows prefer DirectShow for local device indices, but use FFMPEG for network streams
        (RTSP) or file paths to improve compatibility.
        """
        # If a string is provided (e.g., rtsp://...), use FFMPEG backend when available
        if isinstance(camera_index, str):
            api = cv2.CAP_FFMPEG if hasattr(cv2, 'CAP_FFMPEG') else 0
            return cv2.VideoCapture(camera_index, api)

        # Otherwise assume it's a device index
        try:
            idx = int(camera_index)
        except Exception:
            idx = 0

        if os.name == "nt":
            return cv2.VideoCapture(idx, cv2.CAP_DSHOW)
        return cv2.VideoCapture(idx)

    def describe(self):
        if self.mode == "nvidia":
            suffix = " | NVDEC" if self.nvdec_available else ""
            return f"Backend: NVIDIA{suffix}"
        return "Backend: CPU"