#!/usr/bin/env python3
"""
RTSP Camera Grid Viewer
-----------------------
A desktop app to configure RTSP cameras and watch them on a grid.

Requirements:
    pip install PySide6 opencv-python

Run:
    python rtsp_grid_viewer.py

Features
  * Add / edit / remove / reorder cameras (drag in the sidebar), enable/disable with a checkbox
  * Optional username/password fields (injected into the URL, URL-encoded)
  * TCP or UDP RTSP transport per camera, rotation, connection test
  * Grid layouts: Auto, 1x1 ... 5x5, with paging when cameras exceed the grid
  * Double-click a tile for single view, double-click / Esc to return
  * Auto-reconnect with back-off, per-tile FPS and status
  * Snapshots (full resolution) of one or all cameras
  * Only cameras on the current page are streamed (saves CPU / bandwidth)
  * Config saved to ~/.rtsp_grid_viewer.json

Sources can also be a local video file path or a webcam index (e.g. "0") for testing.
"""

from __future__ import annotations

import ipaddress
import json
import re
import socket
import math
import os
import sys
import threading
import time
import urllib.request
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")   # must be set before importing cv2
import cv2  # noqa: E402
import numpy as np  # noqa: E402
from PySide6.QtCore import QObject, QPoint, QRect, Qt, QTimer, Signal
from PySide6.QtGui import QAction, QColor, QFont, QImage, QKeySequence, QPainter, QPen
from PySide6.QtWidgets import (
    QAbstractItemView, QApplication, QCheckBox, QDoubleSpinBox, QGroupBox, QHeaderView,
    QPlainTextEdit, QProgressBar, QTableWidget, QTableWidgetItem, QComboBox, QDialog,
    QDialogButtonBox, QFileDialog, QFormLayout, QFrame, QGridLayout, QHBoxLayout,
    QLabel, QLineEdit, QListWidget, QListWidgetItem, QMainWindow, QMenu, QMessageBox,
    QPushButton, QSizePolicy, QSpinBox, QSplitter, QStatusBar, QToolBar, QVBoxLayout,
    QWidget,
)

APP_NAME = "RTSP Camera Grid"
CONFIG_PATH = Path.home() / ".rtsp_grid_viewer.json"
DEFAULT_SNAPSHOT_DIR = str(Path.home() / "Pictures" / "rtsp_snapshots")
APP_DIR = Path(__file__).resolve().parent
DEFAULT_CLIP_MODEL = str(APP_DIR / "container_clip.onnx")
DEFAULT_CONTAINER_DIR = str(APP_DIR / "container_images")
DEFAULT_CLIP_REFS_DIR = str(APP_DIR / "container_refs")
IDLE_READ_TIMEOUT_MS = 60_000     # how long a quiet camera may send nothing before we reconnect

CLIP_MEAN = np.array([0.48145466, 0.4578275, 0.40821073], dtype=np.float32)
CLIP_STD = np.array([0.26862954, 0.26130258, 0.27577711], dtype=np.float32)
CAPTURE_MODES = ("On arrival / change", "Periodic while present")

LAYOUTS = {
    "Auto": None,
    "1 × 1": (1, 1),
    "2 × 2": (2, 2),
    "3 × 3": (3, 3),
    "4 × 4": (4, 4),
    "5 × 5": (5, 5),
    "2 × 3": (2, 3),
    "3 × 4": (3, 4),
}

# Common URL templates. Replace <ip> with the camera address.
URL_PRESETS = {
    "— Quick fill —": "",
    "Hikvision (main)": "rtsp://<ip>:554/Streaming/Channels/101",
    "Hikvision (sub)": "rtsp://<ip>:554/Streaming/Channels/102",
    "Prama (main)": "rtsp://<ip>:554/Streaming/Channels/101",
    "Prama (sub)": "rtsp://<ip>:554/Streaming/Channels/102",
    "Dahua / Amcrest (main)": "rtsp://<ip>:554/cam/realmonitor?channel=1&subtype=0",
    "Dahua / Amcrest (sub)": "rtsp://<ip>:554/cam/realmonitor?channel=1&subtype=1",
    "Reolink (main)": "rtsp://<ip>:554/h264Preview_01_main",
    "Reolink (sub)": "rtsp://<ip>:554/h264Preview_01_sub",
    "TP-Link Tapo (stream1)": "rtsp://<ip>:554/stream1",
    "GeoVision (main, 8554)": "rtsp://<ip>:8554/CH001.sdp",
    "GeoVision (sub, 8554)": "rtsp://<ip>:8554/CH002.sdp",
    "GeoVision (main, 554)": "rtsp://<ip>:554/CH001.sdp",
    "GeoVision (newer, profile1)": "rtsp://<ip>:554/profile1",
    "Axis": "rtsp://<ip>/axis-media/media.amp",
    "Uniview": "rtsp://<ip>:554/unicast/c1/s0/live",
    "Generic ONVIF": "rtsp://<ip>:554/onvif1",
}


# --------------------------------------------------------------------------- model

@dataclass
class Camera:
    name: str
    url: str
    username: str = ""
    password: str = ""
    transport: str = "tcp"        # "tcp" | "udp"
    rotation: int = 0             # 0 / 90 / 180 / 270
    enabled: bool = True
    auto_capture: bool = True
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])

    def source(self):
        """Value to hand to cv2.VideoCapture."""
        u = self.url.strip()
        if u.isdigit():                      # webcam index
            return int(u)
        return inject_credentials(u, self.username, self.password)

    def display_url(self) -> str:
        return mask_password(str(self.source()))


@dataclass
class Settings:
    layout: str = "Auto"
    max_fps: int = 15
    keep_aspect: bool = True
    show_overlay: bool = True
    snapshot_dir: str = DEFAULT_SNAPSHOT_DIR
    show_sidebar: bool = True
    clip_enabled: bool = True
    clip_model_path: str = DEFAULT_CLIP_MODEL
    container_dir: str = DEFAULT_CONTAINER_DIR
    clip_refs_dir: str = DEFAULT_CLIP_REFS_DIR
    clip_interval_ms: int = 500
    clip_baseline_threshold: float = 0.85
    clip_ref_threshold: float = 0.78
    clip_cooldown_sec: float = 3.0
    clip_capture_mode: str = "On arrival / change"
    clip_stamp_datetime: bool = True


def inject_credentials(url: str, user: str, pwd: str) -> str:
    if not user:
        return url
    parts = urlsplit(url)
    if parts.scheme.lower() not in ("rtsp", "rtsps", "http", "https") or not parts.netloc:
        return url
    if "@" in parts.netloc:                 # URL already carries credentials
        return url
    cred = quote(user, safe="")
    if pwd:
        cred += ":" + quote(pwd, safe="")
    return urlunsplit(parts._replace(netloc=f"{cred}@{parts.netloc}"))


def mask_password(url: str) -> str:
    try:
        parts = urlsplit(url)
        if parts.password:
            netloc = parts.netloc.replace(":" + parts.password + "@", ":•••••@")
            return urlunsplit(parts._replace(netloc=netloc))
    except ValueError:
        pass
    return url


def load_config():
    if CONFIG_PATH.exists():
        try:
            data = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
            s_fields = Settings.__dataclass_fields__
            c_fields = Camera.__dataclass_fields__
            settings = Settings(**{k: v for k, v in data.get("settings", {}).items() if k in s_fields})
            cams = [Camera(**{k: v for k, v in c.items() if k in c_fields}) for c in data.get("cameras", [])]
            return settings, cams
        except Exception as exc:  # corrupted config: keep a backup and start fresh
            backup = CONFIG_PATH.with_suffix(".broken.json")
            CONFIG_PATH.replace(backup)
            print(f"Config unreadable ({exc}); moved to {backup}", file=sys.stderr)
    return Settings(), []


def save_config(settings: Settings, cams: list[Camera]):
    data = {"settings": asdict(settings), "cameras": [asdict(c) for c in cams]}
    tmp = CONFIG_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(CONFIG_PATH)
    try:
        os.chmod(CONFIG_PATH, 0o600)        # passwords are stored in this file
    except OSError:
        pass


# --------------------------------------------------------------------------- capture

class _TransportGate:
    """
    OpenCV's FFmpeg backend reads RTSP options from a process-wide env variable
    at open time. This gate lets any number of opens with the SAME transport run
    in parallel, while opens with a different transport wait their turn.
    """

    def __init__(self):
        self._cv = threading.Condition()
        self._active = None
        self._count = 0

    def acquire(self, transport: str):
        with self._cv:
            while self._count and self._active != transport:
                self._cv.wait()
            self._active = transport
            self._count += 1
            os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{transport}"

    def release(self):
        with self._cv:
            self._count -= 1
            if not self._count:
                self._active = None
            self._cv.notify_all()


_gate = _TransportGate()


def open_capture(source, transport: str = "tcp", timeout_ms: int = 8000):
    if isinstance(source, int):
        return cv2.VideoCapture(source)
    params = []
    # Read timeout is long on purpose: cameras with "smart stream" / low-bitrate-when-idle
    # send almost no frames on a static scene. A short timeout would drop and reconnect
    # them, and every reconnect shows grey smear until the next keyframe arrives.
    for name, ms in (("CAP_PROP_OPEN_TIMEOUT_MSEC", timeout_ms),
                     ("CAP_PROP_READ_TIMEOUT_MSEC", max(timeout_ms, IDLE_READ_TIMEOUT_MS))):
        if hasattr(cv2, name):
            params += [getattr(cv2, name), ms]
    if hasattr(cv2, "CAP_PROP_HW_ACCELERATION"):    # GPU decode; OpenCV falls back to CPU if unavailable
        params += [cv2.CAP_PROP_HW_ACCELERATION, cv2.VIDEO_ACCELERATION_ANY]
    _gate.acquire(transport)
    try:
        try:
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, params)
        except Exception:
            cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG)
    finally:
        _gate.release()
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


def is_live_source(source) -> bool:
    if isinstance(source, int):
        return True
    return "://" in str(source)


ROTATIONS = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


# --------------------------------------------------------------------------- CLIP container capture

def _sanitize_name(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name).strip("_")
    return cleaned or "camera"


def _l2_normalize(vec: np.ndarray) -> np.ndarray:
    v = np.asarray(vec, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(v))
    return v / norm if norm > 1e-12 else v


def stamp_datetime(frame: np.ndarray, captured_at: datetime, camera_name: str | None = None) -> np.ndarray:
    """Draw a legible date and timestamp banner onto a copy of the frame."""
    annotated = frame.copy()
    h, w = annotated.shape[:2]
    timestamp_text = captured_at.strftime("%Y-%m-%d %H:%M:%S")
    label = f"{camera_name} | {timestamp_text}" if camera_name else timestamp_text

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.55, min(1.8, w / 1100.0))
    thickness = max(2, int(round(scale * 2.2)))
    (tw, th), baseline = cv2.getTextSize(label, font, scale, thickness)

    pad_x = max(12, int(16 * scale))
    pad_y = max(8, int(12 * scale))
    margin = max(12, int(16 * scale))
    x1 = margin
    y2 = h - margin
    y1 = max(0, y2 - th - baseline - 2 * pad_y)
    x2 = min(w - 1, x1 + tw + 2 * pad_x)

    overlay = annotated.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.72, annotated, 0.28, 0, annotated)
    text_org = (x1 + pad_x, y2 - pad_y - baseline // 2)
    cv2.putText(annotated, label, text_org, font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
    return annotated


def save_container_image(
    frame: np.ndarray,
    captured_at: datetime,
    output_dir: Path,
    camera_name: str,
    stamp: bool = True,
) -> Path:
    """Save a full-resolution container frame with optional date/time banner."""
    output_dir.mkdir(parents=True, exist_ok=True)
    img = stamp_datetime(frame, captured_at, camera_name=camera_name) if stamp else frame
    prefix = f"{_sanitize_name(camera_name)}_"
    ms = captured_at.microsecond // 1000
    out_path = output_dir / f"{prefix}container_{captured_at:%Y%m%d_%H%M%S}_{ms:03d}.jpg"
    if out_path.exists():
        seq = 1
        while True:
            cand = output_dir / f"{prefix}container_{captured_at:%Y%m%d_%H%M%S}_{ms:03d}_{seq:02d}.jpg"
            if not cand.exists():
                out_path = cand
                break
            seq += 1
    cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return out_path


class ClipEmbedder:
    """Thread-safe wrapper around container_clip.onnx (512-D CLIP visual encoder)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._net = None
        self._ort_session = None
        self._ort_input_name = "image"
        self.model_path = ""
        self.backend = ""
        self.error = ""

    @property
    def ready(self) -> bool:
        return self._net is not None or self._ort_session is not None

    def load(self, model_path: str) -> tuple[bool, str]:
        path = Path(model_path).expanduser()
        with self._lock:
            self._net = None
            self._ort_session = None
            self.model_path = str(path)
            self.backend = ""
            self.error = ""

            if not path.is_file():
                self.error = f"Model not found: {path.name}"
                return False, self.error

            try:
                import onnxruntime as ort  # type: ignore
                sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
                self._ort_session = sess
                self._ort_input_name = sess.get_inputs()[0].name
                self.backend = "onnxruntime"
                return True, f"CLIP ready (onnxruntime · {path.name})"
            except ImportError:
                pass
            except Exception as exc:
                self.error = f"ONNX Runtime load error: {exc}"

            try:
                self._net = cv2.dnn.readNetFromONNX(str(path))
                self.backend = "opencv-dnn"
                self.error = ""
                return True, f"CLIP ready (OpenCV DNN · {path.name})"
            except Exception as exc:
                self.error = f"CLIP load failed: {exc}"
                return False, self.error

    @staticmethod
    def preprocess(frame_bgr: np.ndarray) -> np.ndarray:
        rgb = cv2.cvtColor(
            cv2.resize(frame_bgr, (224, 224), interpolation=cv2.INTER_CUBIC),
            cv2.COLOR_BGR2RGB,
        )
        arr = (rgb.astype(np.float32) / 255.0 - CLIP_MEAN) / CLIP_STD
        return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)

    def embed(self, frame_bgr: np.ndarray) -> np.ndarray | None:
        blob = self.preprocess(frame_bgr)
        with self._lock:
            if self._ort_session is not None:
                out = self._ort_session.run(None, {self._ort_input_name: blob})[0]
                return _l2_normalize(out)
            if self._net is not None:
                self._net.setInput(blob)
                out = self._net.forward()
                return _l2_normalize(out.copy())
        return None


class ClipCameraTracker:
    """
    Per-camera container detector driven by CLIP visual embeddings.

    Works in two modes seamlessly:
      1. Reference-guided: if positive container reference images exist in
         `container_refs/container/`, matches live embeddings against container
         references vs empty-gate baseline/references.
      2. Zero-config baseline: learns the empty gate scene on warmup (or uses a
         saved per-camera baseline) and triggers when CLIP cosine similarity to
         the empty baseline drops below `baseline_threshold`.
    """

    WARMUP_SAMPLES = 5
    CONFIRM_HITS = 2
    EXIT_HITS = 3
    NOVELTY_THRESHOLD = 0.92

    def __init__(self, baseline_emb: np.ndarray | None = None, manual_baseline: bool = False):
        self.baseline_emb = baseline_emb
        self.manual_baseline = manual_baseline
        self._warmup_embs: list[np.ndarray] = []
        self.state = "IDLE" if baseline_emb is not None else "WARMUP"
        self._confirm = 0
        self._exit = 0
        self._last_capture_ts: float | None = None
        self._last_capture_emb: np.ndarray | None = None

    def set_baseline(self, emb: np.ndarray, manual: bool = True):
        self.baseline_emb = _l2_normalize(emb)
        self.manual_baseline = manual
        self._warmup_embs.clear()
        self.state = "IDLE"
        self._confirm = 0
        self._exit = 0

    def reset(self):
        self.baseline_emb = None
        self.manual_baseline = False
        self._warmup_embs.clear()
        self.state = "WARMUP"
        self._confirm = 0
        self._exit = 0

    def process(
        self,
        emb: np.ndarray,
        pos_refs: np.ndarray | None,
        neg_refs: np.ndarray | None,
        baseline_threshold: float,
        ref_threshold: float,
        cooldown_sec: float,
        capture_mode: str,
        now_mono: float | None = None,
    ) -> tuple[bool, str, float, str]:
        """Return (should_capture, state, display_score, detail)."""
        if now_mono is None:
            now_mono = time.monotonic()

        if self.state == "WARMUP":
            self._warmup_embs.append(emb)
            if len(self._warmup_embs) >= self.WARMUP_SAMPLES:
                self.baseline_emb = _l2_normalize(np.mean(self._warmup_embs, axis=0))
                self._warmup_embs.clear()
                self.state = "IDLE"
                return False, self.state, 1.0, "Baseline ready"
            return False, self.state, 0.0, f"Warmup {len(self._warmup_embs)}/{self.WARMUP_SAMPLES}"

        base_sim = float(np.dot(emb, self.baseline_emb)) if self.baseline_emb is not None else 1.0
        neg_sims = [base_sim]
        if neg_refs is not None and len(neg_refs):
            neg_sims.append(float(np.max(neg_refs @ emb)))
        neg_sim = max(neg_sims)

        if pos_refs is not None and len(pos_refs):
            pos_sim = float(np.max(pos_refs @ emb))
            detected = pos_sim >= ref_threshold and pos_sim > neg_sim + 0.01
            score = pos_sim
            detail = f"ref {pos_sim:.2f} | bg {neg_sim:.2f}"
        else:
            detected = base_sim < baseline_threshold
            score = base_sim
            detail = f"bg {base_sim:.2f}"

        if self.state == "IDLE":
            if detected:
                self._confirm += 1
                if self._confirm >= self.CONFIRM_HITS:
                    self.state = "PRESENT"
                    self._confirm = 0
                    self._exit = 0
                    return self._maybe_capture(emb, cooldown_sec, now_mono, force_arrival=True), self.state, score, detail
            else:
                self._confirm = 0
                # Slowly adapt auto-learned empty baseline to daylight drift when clearly idle
                if (
                    not self.manual_baseline
                    and self.baseline_emb is not None
                    and base_sim >= max(baseline_threshold + 0.05, 0.90)
                ):
                    self.baseline_emb = _l2_normalize(0.98 * self.baseline_emb + 0.02 * emb)
            return False, self.state, score, detail

        # self.state == "PRESENT"
        if not detected:
            self._exit += 1
            if self._exit >= self.EXIT_HITS:
                self.state = "IDLE"
                self._confirm = 0
                self._exit = 0
            return False, self.state, score, detail

        self._exit = 0
        if capture_mode == "Periodic while present":
            cap = self._maybe_capture(emb, cooldown_sec, now_mono, force_arrival=True)
        else:
            novel = (
                self._last_capture_emb is None
                or float(np.dot(emb, self._last_capture_emb)) < self.NOVELTY_THRESHOLD
            )
            cap = self._maybe_capture(emb, cooldown_sec, now_mono, force_arrival=novel)
        return cap, self.state, score, detail

    def _maybe_capture(self, emb: np.ndarray, cooldown_sec: float, now_mono: float, force_arrival: bool) -> bool:
        if not force_arrival:
            return False
        if self._last_capture_ts is not None and (now_mono - self._last_capture_ts) < cooldown_sec:
            return False
        self._last_capture_ts = now_mono
        self._last_capture_emb = emb
        return True


class ClipCaptureService(QObject):
    """Background CLIP inference & container image capture service shared across cameras."""

    model_status = Signal(bool, str)              # ready, message
    camera_state = Signal(str, str, float, str)   # cam_id, state, score, detail
    container_captured = Signal(str, str, float)  # cam_id, saved_path, score

    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.settings = settings
        self.embedder = ClipEmbedder()
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._pending: dict[str, tuple[str, np.ndarray]] = {}
        self._trackers: dict[str, ClipCameraTracker] = {}
        self._pos_refs: np.ndarray | None = None
        self._neg_refs: np.ndarray | None = None
        self._running = True
        self._loaded_model_path = ""
        self._loaded_refs_dir = ""
        self._thread = threading.Thread(target=self._run, name="clip-capture", daemon=True)
        self._thread.start()
        QTimer.singleShot(0, self.reload_config)

    def is_enabled(self) -> bool:
        return bool(self.settings.clip_enabled and self.embedder.ready)

    def reload_config(self):
        model_path = self.settings.clip_model_path
        refs_dir = self.settings.clip_refs_dir
        if model_path != self._loaded_model_path or not self.embedder.ready:
            ok, msg = self.embedder.load(model_path)
            self._loaded_model_path = model_path
            self._loaded_refs_dir = ""  # force ref re-encoding with new model
            try:
                self.model_status.emit(ok, msg)
            except RuntimeError:
                pass
        if refs_dir != self._loaded_refs_dir:
            self._loaded_refs_dir = refs_dir
            threading.Thread(target=self._load_references, args=(refs_dir,), daemon=True).start()

    def _baselines_dir(self) -> Path:
        return Path(self.settings.clip_refs_dir) / "baselines"

    def _load_saved_baseline(self, cam_id: str) -> np.ndarray | None:
        p = self._baselines_dir() / f"{_sanitize_name(cam_id)}.npy"
        if not p.is_file():
            return None
        try:
            arr = np.load(str(p))
            return _l2_normalize(arr) if arr.size == 512 else None
        except Exception:
            return None

    def _encode_folder(self, folder: Path) -> np.ndarray | None:
        if not folder.is_dir() or not self.embedder.ready:
            return None
        embs = []
        for p in sorted(folder.iterdir()):
            if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
                img = cv2.imread(str(p))
                if img is not None:
                    emb = self.embedder.embed(img)
                    if emb is not None:
                        embs.append(emb)
        return np.vstack(embs).astype(np.float32) if embs else None

    def _load_references(self, refs_dir_str: str):
        refs_dir = Path(refs_dir_str)
        pos_dir = refs_dir / "container"
        pos = self._encode_folder(pos_dir if pos_dir.is_dir() else refs_dir)
        neg = self._encode_folder(refs_dir / "empty")
        with self._lock:
            self._pos_refs = pos
            self._neg_refs = neg

    def submit(self, cam_id: str, cam_name: str, frame_bgr: np.ndarray):
        if not self.is_enabled() or not self._running:
            return
        with self._cv:
            self._pending[cam_id] = (cam_name, frame_bgr)
            self._cv.notify()

    def set_empty_baseline(self, cam_id: str, frame_bgr: np.ndarray) -> bool:
        if not self.embedder.ready:
            return False
        emb = self.embedder.embed(frame_bgr)
        if emb is None:
            return False
        bdir = self._baselines_dir()
        bdir.mkdir(parents=True, exist_ok=True)
        np.save(str(bdir / f"{_sanitize_name(cam_id)}.npy"), emb)
        with self._lock:
            tracker = self._trackers.setdefault(cam_id, ClipCameraTracker())
            tracker.set_baseline(emb, manual=True)
        try:
            self.camera_state.emit(cam_id, "IDLE", 1.0, "Empty baseline set")
        except RuntimeError:
            pass
        return True

    def reset_baseline(self, cam_id: str):
        p = self._baselines_dir() / f"{_sanitize_name(cam_id)}.npy"
        try:
            p.unlink(missing_ok=True)
        except OSError:
            pass
        with self._lock:
            tracker = self._trackers.get(cam_id)
            if tracker:
                tracker.reset()
        try:
            self.camera_state.emit(cam_id, "WARMUP", 0.0, "Re-learning baseline")
        except RuntimeError:
            pass

    def save_container_reference(self, cam_name: str, frame_bgr: np.ndarray) -> Path | None:
        pos_dir = Path(self.settings.clip_refs_dir) / "container"
        pos_dir.mkdir(parents=True, exist_ok=True)
        path = pos_dir / f"{_sanitize_name(cam_name)}_ref_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        cv2.imwrite(str(path), frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if self.embedder.ready:
            emb = self.embedder.embed(frame_bgr)
            if emb is not None:
                with self._lock:
                    row = emb[None, :].astype(np.float32)
                    self._pos_refs = row if self._pos_refs is None else np.vstack([self._pos_refs, row])
        return path

    def ref_counts(self) -> tuple[int, int]:
        with self._lock:
            p = 0 if self._pos_refs is None else len(self._pos_refs)
            n = 0 if self._neg_refs is None else len(self._neg_refs)
            return p, n

    def clear_camera(self, cam_id: str):
        with self._lock:
            self._pending.pop(cam_id, None)

    def stop(self):
        with self._cv:
            self._running = False
            self._pending.clear()
            self._cv.notify_all()

    def _run(self):
        while self._running:
            with self._cv:
                while self._running and not self._pending:
                    self._cv.wait(timeout=0.5)
                if not self._running:
                    break
                cam_id, (cam_name, frame) = self._pending.popitem()
                pos_refs = self._pos_refs
                neg_refs = self._neg_refs

            if not self.is_enabled():
                continue
            emb = self.embedder.embed(frame)
            if emb is None:
                continue

            with self._lock:
                tracker = self._trackers.get(cam_id)
                if tracker is None:
                    saved = self._load_saved_baseline(cam_id)
                    tracker = ClipCameraTracker(baseline_emb=saved, manual_baseline=saved is not None)
                    self._trackers[cam_id] = tracker
                should_cap, state, score, detail = tracker.process(
                    emb=emb,
                    pos_refs=pos_refs,
                    neg_refs=neg_refs,
                    baseline_threshold=self.settings.clip_baseline_threshold,
                    ref_threshold=self.settings.clip_ref_threshold,
                    cooldown_sec=self.settings.clip_cooldown_sec,
                    capture_mode=self.settings.clip_capture_mode,
                )

            try:
                self.camera_state.emit(cam_id, state, score, detail)
            except RuntimeError:
                self._running = False
                break

            if should_cap:
                try:
                    out_path = save_container_image(
                        frame=frame,
                        captured_at=datetime.now(),
                        output_dir=Path(self.settings.container_dir),
                        camera_name=cam_name,
                        stamp=self.settings.clip_stamp_datetime,
                    )
                    self.container_captured.emit(cam_id, str(out_path), score)
                except Exception as exc:
                    print(f"[CLIP capture] Failed saving container image: {exc}", file=sys.stderr)


class StreamSignals(QObject):
    frame = Signal(QImage)
    state = Signal(str, str)     # state ("connecting" | "live" | "error" | "stopped"), message
    fps = Signal(float)


class StreamWorker:
    """Reads one camera in a daemon thread and emits downscaled QImages."""

    MAX_READ_FAILS = 25

    def __init__(self, cam: Camera, max_fps: int, clip_service: ClipCaptureService | None = None,
                 clip_interval_ms: int = 500):
        self.cam = cam
        self.max_fps = max(1, max_fps)
        self.clip_service = clip_service
        self.clip_interval_ms = max(100, clip_interval_ms)
        self.signals = StreamSignals()
        self.last_frame = None          # full-resolution BGR frame (for snapshots)
        self._target = (640, 360)
        self._running = False
        self._lock = threading.Lock()
        self._thread = None

    # --- control
    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._run, name=f"cam-{self.cam.name}", daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def set_target_size(self, w: int, h: int):
        self._target = (max(1, w), max(1, h))

    def snapshot(self):
        with self._lock:
            return None if self.last_frame is None else self.last_frame.copy()

    # --- helpers
    def _emit(self, sig, *args):
        if not self._running:
            return
        try:
            getattr(self.signals, sig).emit(*args)
        except RuntimeError:            # receiver already deleted
            self._running = False

    def _sleep(self, seconds: float):
        end = time.monotonic() + seconds
        while self._running and time.monotonic() < end:
            time.sleep(0.1)

    def _to_qimage(self, frame):
        tw, th = self._target
        h, w = frame.shape[:2]
        scale = min(tw / w, th / h, 1.0)
        if scale < 0.98:
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w = rgb.shape[:2]
        return QImage(rgb.data, w, h, 3 * w, QImage.Format.Format_RGB888).copy()

    # --- thread body
    def _run(self):
        source = self.cam.source()
        live = is_live_source(source)
        backoff = 1.0
        while self._running:
            self._emit("state", "connecting", "Connecting…")
            cap = open_capture(source, self.cam.transport)
            if not self._running:
                cap.release()
                break
            if not cap.isOpened():
                cap.release()
                self._emit("state", "error", f"Cannot open stream\nretrying in {int(backoff)}s")
                self._sleep(backoff)
                backoff = min(backoff * 2, 30)
                continue

            backoff = 1.0
            self._emit("state", "live", "")
            file_fps = cap.get(cv2.CAP_PROP_FPS) if not live else 0
            frame_period = 1.0 / file_fps if file_fps and file_fps > 0 else 1 / 25
            fails, frames, last_emit, last_clip = 0, 0, 0.0, 0.0
            t0 = time.monotonic()

            while self._running:
                loop_start = time.monotonic()
                # grab() decodes (needed to keep the stream in sync); retrieve() does the costly
                # YUV->BGR conversion, so only do it for frames we actually display.
                ok = cap.grab()
                if not ok and not live:                # local file: loop it
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    ok = cap.grab()
                if not ok:
                    fails += 1
                    if fails >= self.MAX_READ_FAILS:
                        break
                    time.sleep(0.04)
                    continue
                fails = 0

                frames += 1
                now = time.monotonic()
                if now - t0 >= 1.0:
                    self._emit("fps", frames / (now - t0))
                    frames, t0 = 0, now

                need_display = now - last_emit >= 1.0 / self.max_fps
                need_clip = (
                    self.clip_service is not None
                    and self.cam.auto_capture
                    and self.clip_service.is_enabled()
                    and (now - last_clip >= self.clip_interval_ms / 1000.0)
                )

                if need_display or need_clip:
                    ok, frame = cap.retrieve()
                    if ok and frame is not None:
                        if self.cam.rotation in ROTATIONS:
                            frame = cv2.rotate(frame, ROTATIONS[self.cam.rotation])
                        with self._lock:
                            self.last_frame = frame    # snapshots: at most 1/max_fps old
                        if need_display:
                            last_emit = now
                            self._emit("frame", self._to_qimage(frame))
                        if need_clip:
                            last_clip = now
                            self.clip_service.submit(self.cam.id, self.cam.name, frame.copy())

                if not live:                           # play files in real time
                    delay = frame_period - (time.monotonic() - loop_start)
                    if delay > 0:
                        time.sleep(delay)

            cap.release()
            if self._running:
                self._emit("fps", 0.0)
                self._emit("state", "error", "Stream lost\nreconnecting…")
                self._sleep(backoff)
                backoff = min(backoff * 2, 30)


# --------------------------------------------------------------------------- tile widget

STATE_COLORS = {
    "connecting": QColor(240, 180, 40),
    "live": QColor(60, 200, 90),
    "error": QColor(230, 70, 60),
    "stopped": QColor(130, 130, 130),
}


class VideoTile(QWidget):
    doubleClicked = Signal(str)
    selected = Signal(str)
    contextRequested = Signal(str, QPoint)

    def __init__(self, cam: Camera, parent=None):
        super().__init__(parent)
        self.cam = cam
        self.worker: StreamWorker | None = None
        self._image: QImage | None = None
        self._state, self._message, self._fps = "stopped", "Idle", 0.0
        self._clip_state, self._clip_score, self._clip_detail = "", 0.0, ""
        self._capture_flash_until = 0.0
        self.keep_aspect = True
        self.show_overlay = True
        self.is_selected = False
        self.setMinimumSize(160, 90)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent)

    def attach(self, worker: StreamWorker):
        self.worker = worker
        worker.signals.frame.connect(self.on_frame)
        worker.signals.state.connect(self.on_state)
        worker.signals.fps.connect(self.on_fps)
        worker.set_target_size(self.width(), self.height())

    def detach(self):
        if self.worker:
            for sig, slot in ((self.worker.signals.frame, self.on_frame),
                              (self.worker.signals.state, self.on_state),
                              (self.worker.signals.fps, self.on_fps)):
                try:
                    sig.disconnect(slot)
                except (RuntimeError, TypeError):
                    pass
            self.worker.stop()
        self.worker = None
        self._state, self._message, self._fps = "stopped", "Idle", 0.0
        self._clip_state, self._clip_score, self._clip_detail = "", 0.0, ""

    def set_clip_state(self, state: str, score: float, detail: str):
        self._clip_state = state
        self._clip_score = score
        self._clip_detail = detail
        self.update()

    def flash_captured(self):
        self._capture_flash_until = time.monotonic() + 1.5
        self.update()
        QTimer.singleShot(1550, self.update)

    # slots
    def on_frame(self, img: QImage):
        self._image = img
        self.update()

    def on_state(self, state: str, msg: str):
        self._state, self._message = state, msg
        if state != "live":
            self._fps = 0.0
        self.update()

    def on_fps(self, fps: float):
        self._fps = fps

    # Qt events
    def resizeEvent(self, e):
        if self.worker:
            self.worker.set_target_size(self.width(), self.height())
        super().resizeEvent(e)

    def mousePressEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.selected.emit(self.cam.id)
        super().mousePressEvent(e)

    def mouseDoubleClickEvent(self, e):
        if e.button() == Qt.MouseButton.LeftButton:
            self.doubleClicked.emit(self.cam.id)

    def contextMenuEvent(self, e):
        self.selected.emit(self.cam.id)
        self.contextRequested.emit(self.cam.id, e.globalPos())

    def paintEvent(self, _):
        p = QPainter(self)
        r = self.rect()
        p.fillRect(r, QColor(14, 15, 18))

        if self._image is not None and not self._image.isNull():
            p.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)
            if self.keep_aspect:
                sz = self._image.size().scaled(r.size(), Qt.AspectRatioMode.KeepAspectRatio)
                target = QRect(QPoint(r.x() + (r.width() - sz.width()) // 2,
                                      r.y() + (r.height() - sz.height()) // 2), sz)
            else:
                target = r
            p.drawImage(target, self._image)
            if self._state != "live":
                p.fillRect(r, QColor(0, 0, 0, 150))       # dim stale frame

        # centre message
        if self._state != "live" or self._image is None:
            p.setPen(QColor(220, 220, 220))
            f = QFont(self.font())
            f.setPointSize(max(9, min(14, self.height() // 22)))
            p.setFont(f)
            msg = self._message or ("Waiting for video…" if self._state == "live" else "")
            p.drawText(r, Qt.AlignmentFlag.AlignCenter, msg)

        # top overlay bar
        if self.show_overlay:
            bar_h = 24
            p.fillRect(QRect(0, 0, r.width(), bar_h), QColor(0, 0, 0, 150))
            f = QFont(self.font())
            f.setPointSize(9)
            f.setBold(True)
            p.setFont(f)
            p.setPen(QColor(240, 240, 240))
            p.drawText(QRect(10, 0, r.width() - 110, bar_h),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, self.cam.name)
            f.setBold(False)
            p.setFont(f)
            right = f"{self._fps:4.1f} fps" if self._state == "live" else self._state
            p.drawText(QRect(r.width() - 100, 0, 78, bar_h),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight, right)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            p.setBrush(STATE_COLORS.get(self._state, QColor(130, 130, 130)))
            p.setPen(Qt.PenStyle.NoPen)
            p.drawEllipse(QPoint(r.width() - 12, bar_h // 2), 5, 5)

        # CLIP container badge
        flashing = time.monotonic() < self._capture_flash_until
        if self.show_overlay and self.cam.auto_capture and self._clip_state and self._state == "live":
            if flashing:
                badge_bg = QColor(35, 175, 80, 210)
                badge_text = f"CAPTURED · {self._clip_detail}" if self._clip_detail else "CAPTURED"
            elif self._clip_state == "PRESENT":
                badge_bg = QColor(225, 130, 25, 200)
                badge_text = f"CONTAINER · {self._clip_detail}" if self._clip_detail else "CONTAINER"
            elif self._clip_state == "WARMUP":
                badge_bg = QColor(40, 40, 45, 170)
                badge_text = self._clip_detail or "CLIP warmup"
            else:
                badge_bg = QColor(20, 22, 26, 150)
                badge_text = f"CLIP · {self._clip_detail}" if self._clip_detail else "CLIP"
            f = QFont(self.font())
            f.setPointSize(8)
            f.setBold(flashing or self._clip_state == "PRESENT")
            p.setFont(f)
            fm = p.fontMetrics()
            bw = min(r.width() - 16, fm.horizontalAdvance(badge_text) + 14)
            bh = 20
            brect = QRect(8, r.height() - bh - 8, bw, bh)
            p.fillRect(brect, badge_bg)
            p.setPen(QColor(250, 250, 250))
            p.drawText(brect.adjusted(6, 0, -6, 0),
                       Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft, badge_text)

        # capture flash / selection border
        if flashing:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(60, 220, 100), 3))
            p.drawRect(r.adjusted(2, 2, -2, -2))
        elif self.is_selected:
            p.setBrush(Qt.BrushStyle.NoBrush)
            p.setPen(QPen(QColor(70, 150, 255), 2))
            p.drawRect(r.adjusted(1, 1, -1, -1))
        p.end()


# --------------------------------------------------------------------------- dialogs

class _TestSignals(QObject):
    done = Signal(bool, str)


class CameraDialog(QDialog):
    def __init__(self, parent=None, cam: Camera | None = None):
        super().__init__(parent)
        self.setWindowTitle("Edit camera" if cam else "Add camera")
        self.setMinimumWidth(520)
        self._cam_id = cam.id if cam else None

        self.name = QLineEdit(cam.name if cam else "")
        self.name.setPlaceholderText("e.g. Front door")
        self.preset = QComboBox()
        self.preset.addItems(URL_PRESETS.keys())
        self.preset.currentTextChanged.connect(self._apply_preset)
        self.url = QLineEdit(cam.url if cam else "")
        self.url.setPlaceholderText("rtsp://192.168.1.64:554/Streaming/Channels/101")
        self.user = QLineEdit(cam.username if cam else "")
        self.user.setPlaceholderText("optional")
        self.pwd = QLineEdit(cam.password if cam else "")
        self.pwd.setEchoMode(QLineEdit.EchoMode.Password)
        self.pwd.setPlaceholderText("optional")
        show_pwd = QCheckBox("Show")
        show_pwd.toggled.connect(lambda on: self.pwd.setEchoMode(
            QLineEdit.EchoMode.Normal if on else QLineEdit.EchoMode.Password))
        pwd_row = QHBoxLayout()
        pwd_row.addWidget(self.pwd)
        pwd_row.addWidget(show_pwd)

        self.transport = QComboBox()
        self.transport.addItems(["tcp", "udp"])
        self.transport.setCurrentText(cam.transport if cam else "tcp")
        self.rotation = QComboBox()
        self.rotation.addItems(["0", "90", "180", "270"])
        self.rotation.setCurrentText(str(cam.rotation if cam else 0))
        self.enabled = QCheckBox("Show in grid")
        self.enabled.setChecked(cam.enabled if cam else True)
        self.auto_capture = QCheckBox("Auto-capture containers (CLIP)")
        self.auto_capture.setChecked(cam.auto_capture if cam else True)

        self.test_btn = QPushButton("Test connection")
        self.test_btn.clicked.connect(self._test)
        self.test_result = QLabel("")
        self.test_result.setWordWrap(True)

        form = QFormLayout()
        form.addRow("Name", self.name)
        form.addRow("Template", self.preset)
        form.addRow("Stream URL", self.url)
        form.addRow("Username", self.user)
        form.addRow("Password", pwd_row)
        form.addRow("Transport", self.transport)
        form.addRow("Rotation (°)", self.rotation)
        form.addRow("", self.enabled)
        form.addRow("", self.auto_capture)
        test_row = QHBoxLayout()
        test_row.addWidget(self.test_btn)
        test_row.addWidget(self.test_result, 1)
        form.addRow("", test_row)

        hint = QLabel("Tip: a webcam index like <b>0</b> or a local video file path also works.")
        hint.setStyleSheet("color: gray;")
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept)
        buttons.rejected.connect(self.reject)

        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(hint)
        lay.addWidget(buttons)

        self._test_signals = _TestSignals()
        self._test_signals.done.connect(self._test_done)

    def _apply_preset(self, key):
        tpl = URL_PRESETS.get(key, "")
        if not tpl:
            return
        host = urlsplit(self.url.text()).hostname if "://" in self.url.text() else None
        self.url.setText(tpl.replace("<ip>", host or "<ip>"))
        if "<ip>" in self.url.text():
            start = self.url.text().index("<ip>")
            self.url.setFocus()
            self.url.setSelection(start, 4)

    def camera(self) -> Camera:
        cam = Camera(
            name=self.name.text().strip() or "Camera",
            url=self.url.text().strip(),
            username=self.user.text().strip(),
            password=self.pwd.text(),
            transport=self.transport.currentText(),
            rotation=int(self.rotation.currentText()),
            enabled=self.enabled.isChecked(),
            auto_capture=self.auto_capture.isChecked(),
        )
        if self._cam_id:
            cam.id = self._cam_id
        return cam

    def _accept(self):
        if not self.url.text().strip() or "<ip>" in self.url.text():
            QMessageBox.warning(self, APP_NAME, "Please enter a valid stream URL.")
            return
        self.accept()

    def _test(self):
        cam = self.camera()
        if not cam.url:
            self.test_result.setText("Enter a URL first.")
            return
        self.test_btn.setEnabled(False)
        self.test_result.setStyleSheet("")
        self.test_result.setText("Testing…")
        sig = self._test_signals

        def run():
            t = time.monotonic()
            cap = open_capture(cam.source(), cam.transport)
            ok, frame = (cap.read() if cap.isOpened() else (False, None))
            fps = cap.get(cv2.CAP_PROP_FPS) if cap.isOpened() else 0
            cap.release()
            dt = time.monotonic() - t
            try:
                if ok and frame is not None:
                    h, w = frame.shape[:2]
                    extra = f", {fps:.0f} fps" if 0 < fps < 200 else ""
                    sig.done.emit(True, f"OK — {w}×{h}{extra} (in {dt:.1f}s)")
                else:
                    sig.done.emit(False, "Failed — could not read a frame. Check URL, credentials, "
                                         "network and try the other transport.")
            except RuntimeError:
                pass  # dialog closed

        threading.Thread(target=run, daemon=True).start()

    def _test_done(self, ok, msg):
        self.test_btn.setEnabled(True)
        self.test_result.setStyleSheet("color: #3c3;" if ok else "color: #e55;")
        self.test_result.setText(msg)


class SettingsDialog(QDialog):
    def __init__(self, settings: Settings, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Settings")
        self.setMinimumWidth(520)
        self.max_fps = QSpinBox()
        self.max_fps.setRange(1, 60)
        self.max_fps.setValue(settings.max_fps)
        self.max_fps.setSuffix(" fps")
        self.keep_aspect = QCheckBox("Keep aspect ratio")
        self.keep_aspect.setChecked(settings.keep_aspect)
        self.overlay = QCheckBox("Show name / status overlay")
        self.overlay.setChecked(settings.show_overlay)
        self.snap_dir = QLineEdit(settings.snapshot_dir)
        browse = QPushButton("Browse…")
        browse.clicked.connect(lambda: self._browse_dir(self.snap_dir, "Snapshot folder"))
        row = QHBoxLayout()
        row.addWidget(self.snap_dir)
        row.addWidget(browse)

        form = QFormLayout()
        form.addRow("Display rate cap", self.max_fps)
        form.addRow("", self.keep_aspect)
        form.addRow("", self.overlay)
        form.addRow("Snapshot folder", row)

        # CLIP container auto-capture settings
        self.clip_enabled = QCheckBox("Enable CLIP container auto-capture")
        self.clip_enabled.setChecked(settings.clip_enabled)
        self.clip_model = QLineEdit(settings.clip_model_path)
        model_btn = QPushButton("Browse…")
        model_btn.clicked.connect(self._browse_model)
        model_row = QHBoxLayout()
        model_row.addWidget(self.clip_model)
        model_row.addWidget(model_btn)

        self.container_dir = QLineEdit(settings.container_dir)
        cdir_btn = QPushButton("Browse…")
        cdir_btn.clicked.connect(lambda: self._browse_dir(self.container_dir, "Container output folder"))
        cdir_row = QHBoxLayout()
        cdir_row.addWidget(self.container_dir)
        cdir_row.addWidget(cdir_btn)

        self.refs_dir = QLineEdit(settings.clip_refs_dir)
        refs_btn = QPushButton("Browse…")
        refs_btn.clicked.connect(lambda: self._browse_dir(self.refs_dir, "Reference images folder"))
        refs_row = QHBoxLayout()
        refs_row.addWidget(self.refs_dir)
        refs_row.addWidget(refs_btn)

        self.capture_mode = QComboBox()
        self.capture_mode.addItems(CAPTURE_MODES)
        self.capture_mode.setCurrentText(
            settings.clip_capture_mode if settings.clip_capture_mode in CAPTURE_MODES else CAPTURE_MODES[0]
        )
        self.clip_interval = QSpinBox()
        self.clip_interval.setRange(100, 5000)
        self.clip_interval.setSingleStep(100)
        self.clip_interval.setValue(settings.clip_interval_ms)
        self.clip_interval.setSuffix(" ms")

        self.base_thresh = QDoubleSpinBox()
        self.base_thresh.setRange(0.50, 0.98)
        self.base_thresh.setSingleStep(0.01)
        self.base_thresh.setDecimals(2)
        self.base_thresh.setValue(settings.clip_baseline_threshold)
        self.base_thresh.setToolTip("Trigger when similarity to empty baseline drops below this value.")

        self.ref_thresh = QDoubleSpinBox()
        self.ref_thresh.setRange(0.50, 0.98)
        self.ref_thresh.setSingleStep(0.01)
        self.ref_thresh.setDecimals(2)
        self.ref_thresh.setValue(settings.clip_ref_threshold)
        self.ref_thresh.setToolTip("Trigger when similarity to container reference images reaches this value.")

        self.cooldown = QDoubleSpinBox()
        self.cooldown.setRange(0.5, 120.0)
        self.cooldown.setSingleStep(0.5)
        self.cooldown.setDecimals(1)
        self.cooldown.setValue(settings.clip_cooldown_sec)
        self.cooldown.setSuffix(" s")

        self.stamp_dt = QCheckBox("Stamp date & time on captured container images")
        self.stamp_dt.setChecked(settings.clip_stamp_datetime)

        clip_box = QGroupBox("Container Auto-Capture (container_clip.onnx)")
        cf = QFormLayout(clip_box)
        cf.addRow("", self.clip_enabled)
        cf.addRow("ONNX model", model_row)
        cf.addRow("Output folder", cdir_row)
        cf.addRow("Reference folder", refs_row)
        cf.addRow("Capture mode", self.capture_mode)
        cf.addRow("Check interval", self.clip_interval)
        cf.addRow("Empty baseline threshold", self.base_thresh)
        cf.addRow("Reference match threshold", self.ref_thresh)
        cf.addRow("Cooldown", self.cooldown)
        cf.addRow("", self.stamp_dt)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        lay = QVBoxLayout(self)
        lay.addLayout(form)
        lay.addWidget(clip_box)
        lay.addWidget(buttons)

    def _browse_dir(self, target: QLineEdit, title: str):
        d = QFileDialog.getExistingDirectory(self, title, target.text())
        if d:
            target.setText(d)

    def _browse_model(self):
        p, _ = QFileDialog.getOpenFileName(
            self, "Select CLIP ONNX model", self.clip_model.text(), "ONNX Models (*.onnx);;All Files (*)"
        )
        if p:
            self.clip_model.setText(p)

    def apply_to(self, s: Settings):
        s.max_fps = self.max_fps.value()
        s.keep_aspect = self.keep_aspect.isChecked()
        s.show_overlay = self.overlay.isChecked()
        s.snapshot_dir = self.snap_dir.text().strip() or DEFAULT_SNAPSHOT_DIR
        s.clip_enabled = self.clip_enabled.isChecked()
        s.clip_model_path = self.clip_model.text().strip() or DEFAULT_CLIP_MODEL
        s.container_dir = self.container_dir.text().strip() or DEFAULT_CONTAINER_DIR
        s.clip_refs_dir = self.refs_dir.text().strip() or DEFAULT_CLIP_REFS_DIR
        s.clip_capture_mode = self.capture_mode.currentText()
        s.clip_interval_ms = self.clip_interval.value()
        s.clip_baseline_threshold = self.base_thresh.value()
        s.clip_ref_threshold = self.ref_thresh.value()
        s.clip_cooldown_sec = self.cooldown.value()
        s.clip_stamp_datetime = self.stamp_dt.isChecked()


# --------------------------------------------------------------------------- brand auto-detect

BRANDS = ("Hikvision", "GeoVision")

# Make names as people write them -> the URL family they use.
# Prama (India) and HiWatch are Hikvision OEM brands and use Hikvision's URLs.
BRAND_ALIASES = {
    "hikvision": "Hikvision", "hik": "Hikvision", "hikvison": "Hikvision",
    "prama": "Hikvision", "prama-hikvision": "Hikvision", "hiwatch": "Hikvision",
    "geovision": "GeoVision", "geo": "GeoVision", "gv": "GeoVision", "geovison": "GeoVision",
}


def _port_open(host: str, port: int, timeout: float = 1.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _http_brand_hint(host: str, timeout: float = 2.0) -> str | None:
    """Look at the camera's web page / Server header for a brand hint."""
    try:
        req = urllib.request.Request(f"http://{host}/", headers={"User-Agent": "Mozilla/5.0"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        with opener.open(req, timeout=timeout) as r:
            text = (str(r.headers) + r.read(4096).decode("latin-1", "ignore")).lower()
    except urllib.error.HTTPError as e:
        text = (str(e.headers) or "").lower()
    except Exception:
        return None
    if any(k in text for k in ("hikvision", "app-webs", "dnvrs-webs", "doc/page/login", "isapi")):
        return "Hikvision"
    if any(k in text for k in ("geovision", "geohttpserver", "gv-")):
        return "GeoVision"
    return None


def brand_candidates(brand: str, host: str, sub: bool):
    """Ordered (port, path) guesses for a brand. Sub-stream first if requested, main as fallback."""
    if brand == "Hikvision":
        paths = [(554, "/Streaming/Channels/102"), (554, "/Streaming/Channels/101")]
        return paths if sub else paths[::-1]
    main = [(8554, "/CH001.sdp"), (554, "/CH001.sdp"), (554, "/profile1"), (554, "/media/video1")]
    subs = [(8554, "/CH002.sdp"), (554, "/CH002.sdp"), (554, "/profile2"), (554, "/media/video2")]
    return subs + main if sub else main


def detect_camera(host, creds, brand_choice="Auto-detect", sub=False, cancelled=lambda: False,
                  progress=lambda msg: None, timeout_ms=5000):
    """
    Try likely RTSP URLs for `host`. `creds` maps brand -> (user, password).
    Returns dict(brand, url, width, height, ok, note).
    """
    open_ports = {p for p in (554, 8554) if _port_open(host, p)}
    if not open_ports:
        return dict(ok=False, brand=None, url=None, note="RTSP ports 554/8554 closed or host unreachable")

    if brand_choice in BRANDS:
        order = [brand_choice]
    else:
        hint = _http_brand_hint(host)
        if hint:
            order = [hint] + [b for b in BRANDS if b != hint]
        elif open_ports == {8554}:
            order = ["GeoVision", "Hikvision"]
        else:
            order = ["Hikvision", "GeoVision"]

    best_guess = None
    for brand in order:
        user, pwd = creds.get(brand, ("", ""))
        for port, path in brand_candidates(brand, host, sub):
            if cancelled():
                return dict(ok=False, brand=None, url=None, note="Cancelled")
            if port not in open_ports:
                continue
            url = f"rtsp://{host}:{port}{path}"
            best_guess = best_guess or (brand, url)
            progress(f"Trying {brand} {port}{path}")
            cap = open_capture(inject_credentials(url, user, pwd), "tcp", timeout_ms)
            ok, frame = cap.read() if cap.isOpened() else (False, None)
            cap.release()
            if ok and frame is not None:
                h, w = frame.shape[:2]
                return dict(ok=True, brand=brand, url=url, width=w, height=h, note=f"{w}×{h}")
    brand, url = best_guess or (order[0], None)
    return dict(ok=False, brand=brand, url=url,
                note="Port open but no stream — check username/password")


_HOST_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9\-]*(\.[A-Za-z0-9\-]+)+")
_RANGE_RE = re.compile(r"(\d+\.\d+\.\d+\.)(\d+)-(\d+)")


def parse_entries(text: str) -> list[tuple[str, str | None, str]]:
    """
    Parse pasted text into (host, brand, make) tuples.

    Accepts plain IP lists, ranges (10.0.0.20-25), or tables copied from a
    spreadsheet such as "10.189.36.13<TAB>geovision". A make on the same line
    picks the brand (Prama -> Hikvision URLs). Header rows and other words
    are ignored.
    """
    seen, out = set(), []
    for line in text.splitlines():
        tokens = [t for t in re.split(r"[\s,;|]+", line.strip()) if t]
        hosts, brand, make = [], None, ""
        for tok in tokens:
            m = _RANGE_RE.fullmatch(tok)
            if m:
                hosts += [f"{m.group(1)}{i}" for i in range(int(m.group(2)), int(m.group(3)) + 1)]
                continue
            try:
                ipaddress.ip_address(tok)
                hosts.append(tok)
                continue
            except ValueError:
                pass
            alias = BRAND_ALIASES.get(tok.lower())
            if alias:
                brand, make = alias, tok[:1].upper() + tok[1:].lower()
                if make.lower() == "geovision":
                    make = "GeoVision"
                elif make.lower() == "hikvision":
                    make = "Hikvision"
            elif _HOST_RE.fullmatch(tok):           # e.g. cam1.local
                hosts.append(tok)
        for h in hosts:
            if h not in seen:
                seen.add(h)
                out.append((h, brand, make or (brand or "")))
    return out


def parse_hosts(text: str) -> list[str]:
    return [h for h, _, _ in parse_entries(text)]


class _DetectSignals(QObject):
    row = Signal(int, str, str, str)   # row, status, brand, detail
    result = Signal(int, dict)
    finished = Signal()


class BulkAddDialog(QDialog):
    """Paste many IPs, give credentials per brand, auto-detect and add."""

    def __init__(self, existing_hosts: set[str], parent=None):
        super().__init__(parent)
        self.setWindowTitle("Bulk add cameras")
        self.resize(820, 680)
        self.existing_hosts = existing_hosts
        self.results: dict[int, dict] = {}
        self.hosts: list[str] = []
        self.makes: list[str] = []
        self._cancel = False
        self._pool = None

        self.ip_edit = QPlainTextEdit()
        self.ip_edit.setPlaceholderText(
            "One IP per line, or paste a table copied from Excel, e.g.\n"
            "10.189.36.13    geovision\n10.189.36.31    Prama\n"
            "A make on the line picks the brand. Ranges like 10.0.0.20-25 work too.")
        self.ip_edit.setMaximumHeight(150)

        self.brand = QComboBox()
        self.brand.addItems(["Auto-detect", *BRANDS])
        self.sub = QCheckBox("Prefer sub-stream (lighter — recommended for big grids)")
        self.sub.setChecked(True)
        self.prefix = QLineEdit("Cam")

        cred_box = QGroupBox("Credentials")
        cg = QGridLayout(cred_box)
        self.cred_fields = {}
        for row, b in enumerate(BRANDS):
            u, p = QLineEdit("admin"), QLineEdit()
            p.setEchoMode(QLineEdit.EchoMode.Password)
            p.setPlaceholderText("password")
            cg.addWidget(QLabel("Hikvision / Prama" if b == "Hikvision" else b), row, 0)
            cg.addWidget(u, row, 1)
            cg.addWidget(p, row, 2)
            self.cred_fields[b] = (u, p)

        opts = QFormLayout()
        opts.addRow("Brand if not given", self.brand)
        opts.addRow("Name prefix", self.prefix)
        opts.addRow("", self.sub)

        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["IP", "Status", "Brand", "Details"])
        self.table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.progress = QProgressBar()
        self.progress.setVisible(False)
        self.add_failed = QCheckBox("Also add cameras that failed (best-guess URL, fix later via Edit)")

        self.detect_btn = QPushButton("Detect")
        self.detect_btn.setDefault(True)
        self.detect_btn.clicked.connect(self._start)
        self.add_btn = QPushButton("Add cameras")
        self.add_btn.setEnabled(False)
        self.add_btn.clicked.connect(self.accept)
        cancel = QPushButton("Close")
        cancel.clicked.connect(self.reject)
        btns = QHBoxLayout()
        btns.addWidget(self.progress, 1)
        btns.addWidget(self.detect_btn)
        btns.addWidget(self.add_btn)
        btns.addWidget(cancel)

        lay = QVBoxLayout(self)
        lay.addWidget(QLabel("<b>Camera IPs</b>"))
        lay.addWidget(self.ip_edit)
        top = QHBoxLayout()
        top.addLayout(opts, 1)
        top.addWidget(cred_box, 1)
        lay.addLayout(top)
        lay.addWidget(self.table, 1)
        lay.addWidget(self.add_failed)
        lay.addLayout(btns)

        self._sig = _DetectSignals()
        self._sig.row.connect(self._set_row)
        self._sig.result.connect(self._on_result)
        self._sig.finished.connect(self._done)

    def _set_row(self, r, status, brand, detail):
        for c, v in ((1, status), (2, brand), (3, detail)):
            if v is not None:
                self.table.setItem(r, c, QTableWidgetItem(v))

    def _start(self):
        entries = parse_entries(self.ip_edit.toPlainText())
        self.hosts = [h for h, _, _ in entries]
        self.makes = [mk for _, _, mk in entries]
        brands = [b for _, b, _ in entries]
        if not self.hosts:
            QMessageBox.information(self, APP_NAME, "Paste at least one IP address.")
            return
        self.results.clear()
        self.table.setRowCount(len(self.hosts))
        creds = {b: (u.text().strip(), p.text()) for b, (u, p) in self.cred_fields.items()}
        default_brand, sub = self.brand.currentText(), self.sub.isChecked()
        todo = []
        for r, h in enumerate(self.hosts):
            self.table.setItem(r, 0, QTableWidgetItem(h))
            label = self._brand_label(brands[r], self.makes[r])
            if h in self.existing_hosts:
                self._set_row(r, "Skipped", label, "Already in camera list")
            else:
                self._set_row(r, "Queued", label, "")
                todo.append((r, h, brands[r] or default_brand))
        if not todo:
            return
        self.detect_btn.setEnabled(False)
        self.add_btn.setEnabled(False)
        self.progress.setVisible(True)
        self.progress.setRange(0, len(todo))
        self.progress.setValue(0)
        self._cancel = False
        sig, remaining = self._sig, [len(todo)]
        lock = threading.Lock()

        def job(r, h, brand):
            try:
                sig.row.emit(r, "Checking…", None, "")
                res = detect_camera(h, creds, brand, sub, cancelled=lambda: self._cancel,
                                    progress=lambda m: sig.row.emit(r, "Checking…", None, m))
                sig.result.emit(r, res)
            except RuntimeError:
                return
            finally:
                with lock:
                    remaining[0] -= 1
                    last = remaining[0] == 0
                if last:
                    try:
                        sig.finished.emit()
                    except RuntimeError:
                        pass

        self._pool = ThreadPoolExecutor(max_workers=8)
        for r, h, b in todo:
            self._pool.submit(job, r, h, b)
        self._pool.shutdown(wait=False)

    @staticmethod
    def _brand_label(brand, make):
        if not brand:
            return ""
        return brand if not make or make.lower() == brand.lower() else f"{make} ({brand})"

    def _on_result(self, r, res):
        self.results[r] = res
        self.progress.setValue(self.progress.value() + 1)
        if res["ok"]:
            self._set_row(r, "✔ OK", self._brand_label(res["brand"], self.makes[r]),
                          f'{res["note"]}  —  {res["url"]}')
            self.table.item(r, 1).setForeground(QColor(40, 170, 70))
        else:
            self._set_row(r, "✘ Failed", self._brand_label(res.get("brand"), self.makes[r]), res["note"])
            self.table.item(r, 1).setForeground(QColor(210, 60, 50))

    def _done(self):
        self.table.resizeColumnToContents(2)
        self.detect_btn.setEnabled(True)
        self.detect_btn.setText("Detect again")
        ok = sum(1 for v in self.results.values() if v["ok"])
        self.add_btn.setEnabled(bool(self.results))
        self.add_btn.setText(f"Add {ok} camera(s)" if ok else "Add cameras")

    def cameras(self) -> list[Camera]:
        cams = []
        prefix = self.prefix.text().strip()
        for r in sorted(self.results):
            res = self.results[r]
            if not res["ok"] and not (self.add_failed.isChecked() and res.get("url")):
                continue
            host = self.hosts[r]
            brand = res.get("brand") or ""
            user, pwd = (f.text() for f in self.cred_fields[brand]) if brand in self.cred_fields else ("", "")
            short = host.split(".")[-1] if host.replace(".", "").isdigit() else host
            make = self.makes[r] or brand
            cams.append(Camera(name=f"{prefix} {short} · {make}".strip(), url=res["url"],
                               username=user.strip(), password=pwd, enabled=True))
        return cams

    def done(self, code):
        self._cancel = True
        super().done(code)


# --------------------------------------------------------------------------- main window

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_NAME)
        self.resize(1400, 860)
        self.settings, self.cameras = load_config()
        self.tiles: dict[str, VideoTile] = {}
        self.workers: dict[str, StreamWorker] = {}
        self.page = 0
        self.solo_id: str | None = None
        self.selected_id: str | None = None
        self._fillers: list[QWidget] = []
        self._captured_count = 0
        self._clip_status_text = "CLIP: loading…"

        self.clip_service = ClipCaptureService(self.settings, self)
        self.clip_service.model_status.connect(self._on_clip_model_status)
        self.clip_service.camera_state.connect(self._on_clip_camera_state)
        self.clip_service.container_captured.connect(self._on_container_captured)

        self._build_ui()
        self._populate_list()
        self.refresh_grid()

        self._status_timer = QTimer(self)
        self._status_timer.timeout.connect(self._update_status)
        self._status_timer.start(1000)

    # ---------------- UI construction
    def _build_ui(self):
        tb = QToolBar("Main")
        tb.setMovable(False)
        tb.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextOnly)
        self.addToolBar(tb)

        def act(text, slot, shortcut=None, tip=None):
            a = QAction(text, self)
            a.triggered.connect(slot)
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            if tip:
                a.setToolTip(tip)
            self.addAction(a)
            return a

        tb.addAction(act("＋ Add camera", self.add_camera, "Ctrl+N"))
        tb.addAction(act("Bulk add / detect…", self.bulk_add, "Ctrl+Shift+N"))
        tb.addSeparator()
        tb.addWidget(QLabel(" Layout "))
        self.layout_combo = QComboBox()
        self.layout_combo.addItems(LAYOUTS.keys())
        self.layout_combo.setCurrentText(self.settings.layout if self.settings.layout in LAYOUTS else "Auto")
        self.layout_combo.currentTextChanged.connect(self._layout_changed)
        tb.addWidget(self.layout_combo)
        self.prev_act = act("◀", lambda: self._change_page(-1), "PgUp", "Previous page")
        self.next_act = act("▶", lambda: self._change_page(1), "PgDown", "Next page")
        tb.addAction(self.prev_act)
        self.page_label = QLabel(" 1/1 ")
        tb.addWidget(self.page_label)
        tb.addAction(self.next_act)
        tb.addSeparator()
        tb.addAction(act("Snapshot", self.snapshot_selected, "Ctrl+S", "Snapshot of selected camera"))
        tb.addAction(act("Snapshot all", self.snapshot_all, "Ctrl+Shift+S"))
        tb.addAction(act("Reconnect all", self.reconnect_all, "Ctrl+R"))
        tb.addSeparator()
        self.clip_act = QAction("Auto-Capture (CLIP)", self)
        self.clip_act.setCheckable(True)
        self.clip_act.setChecked(self.settings.clip_enabled)
        self.clip_act.setToolTip("Automatically capture container images using container_clip.onnx")
        self.clip_act.toggled.connect(self._toggle_clip_capture)
        tb.addAction(self.clip_act)
        tb.addSeparator()
        tb.addAction(act("Sidebar", self.toggle_sidebar, "Ctrl+B"))
        tb.addAction(act("Fullscreen", self.toggle_fullscreen, "F11"))
        tb.addAction(act("Settings", self.open_settings, "Ctrl+,"))
        act("Exit view", self._escape, "Esc")

        # sidebar
        self.sidebar = QWidget()
        sl = QVBoxLayout(self.sidebar)
        sl.setContentsMargins(6, 6, 6, 6)
        title = QLabel("<b>Cameras</b>")
        self.cam_list = QListWidget()
        self.cam_list.setDragDropMode(QAbstractItemView.DragDropMode.InternalMove)
        self.cam_list.itemChanged.connect(self._list_item_changed)
        self.cam_list.itemDoubleClicked.connect(lambda it: self.edit_camera(it.data(Qt.ItemDataRole.UserRole)))
        self.cam_list.model().rowsMoved.connect(self._list_reordered)
        self.cam_list.currentItemChanged.connect(
            lambda cur, _: cur and self._select(cur.data(Qt.ItemDataRole.UserRole)))
        btns = QHBoxLayout()
        for text, slot in (("Add", self.add_camera), ("Bulk…", self.bulk_add), ("Edit", lambda: self.edit_camera(self.selected_id)),
                           ("Remove", lambda: self.remove_camera(self.selected_id))):
            b = QPushButton(text)
            b.clicked.connect(slot)
            btns.addWidget(b)
        hint = QLabel("Drag to reorder · tick to show")
        hint.setStyleSheet("color: gray; font-size: 11px;")
        sl.addWidget(title)
        sl.addWidget(self.cam_list, 1)
        sl.addLayout(btns)
        sl.addWidget(hint)
        self.sidebar.setMinimumWidth(200)

        # grid
        self.grid_host = QFrame()
        self.grid_host.setStyleSheet("background:#0b0c0e;")
        self.grid = QGridLayout(self.grid_host)
        self.grid.setContentsMargins(2, 2, 2, 2)
        self.grid.setSpacing(2)
        self.empty_label = QLabel("No cameras yet.\nClick “＋ Add camera” or “Bulk add / detect…” to get started.")
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setStyleSheet("color:#aaa; font-size:16px;")

        self.splitter = QSplitter()
        self.splitter.addWidget(self.sidebar)
        self.splitter.addWidget(self.grid_host)
        self.splitter.setStretchFactor(1, 1)
        self.splitter.setSizes([240, 1160])
        self.setCentralWidget(self.splitter)
        self.sidebar.setVisible(self.settings.show_sidebar)

        self.setStatusBar(QStatusBar())
        self.stats_label = QLabel()
        self.statusBar().addPermanentWidget(self.stats_label)
        self.statusBar().showMessage("Double-click a tile for single view · right-click for options", 8000)

    # ---------------- sidebar list
    def _populate_list(self):
        self.cam_list.blockSignals(True)
        self.cam_list.clear()
        for cam in self.cameras:
            it = QListWidgetItem(cam.name)
            it.setData(Qt.ItemDataRole.UserRole, cam.id)
            it.setToolTip(cam.display_url())
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable | Qt.ItemFlag.ItemIsDragEnabled)
            it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsDropEnabled)
            it.setCheckState(Qt.CheckState.Checked if cam.enabled else Qt.CheckState.Unchecked)
            self.cam_list.addItem(it)
            if cam.id == self.selected_id:
                self.cam_list.setCurrentItem(it)
        self.cam_list.blockSignals(False)

    def _list_item_changed(self, item):
        cam = self._cam(item.data(Qt.ItemDataRole.UserRole))
        if cam:
            cam.enabled = item.checkState() == Qt.CheckState.Checked
            self._save()
            self.refresh_grid()

    def _list_reordered(self, *_):
        order = [self.cam_list.item(i).data(Qt.ItemDataRole.UserRole) for i in range(self.cam_list.count())]
        by_id = {c.id: c for c in self.cameras}
        self.cameras = [by_id[i] for i in order if i in by_id]
        self._save()
        self.refresh_grid()

    # ---------------- grid
    def _visible_cameras(self):
        enabled = [c for c in self.cameras if c.enabled]
        if self.solo_id:
            cam = self._cam(self.solo_id)
            if cam and cam.enabled:
                return [cam], 1, 1, 1
            self.solo_id = None
        n = len(enabled)
        dims = LAYOUTS.get(self.layout_combo.currentText())
        if dims is None:                                   # auto
            cols = max(1, math.ceil(math.sqrt(n)))
            rows = max(1, math.ceil(n / cols)) if n else 1
            return enabled, rows, cols, 1
        rows, cols = dims
        per_page = rows * cols
        pages = max(1, math.ceil(n / per_page))
        self.page = min(self.page, pages - 1)
        start = self.page * per_page
        return enabled[start:start + per_page], rows, cols, pages

    def refresh_grid(self):
        visible, rows, cols, pages = self._visible_cameras()
        visible_ids = {c.id for c in visible}

        # stop streams that are no longer visible
        for cid in list(self.tiles):
            if cid not in visible_ids:
                tile = self.tiles.pop(cid)
                tile.detach()
                self.workers.pop(cid, None)
                self.clip_service.clear_camera(cid)
                tile.setParent(None)
                tile.deleteLater()

        # clear layout (fillers are throw-away, tiles are reused)
        while self.grid.count():
            self.grid.takeAt(0)
        for f in self._fillers:
            f.setParent(None)
            f.deleteLater()
        self._fillers.clear()
        for r in range(10):
            self.grid.setRowStretch(r, 0)
            self.grid.setColumnStretch(r, 0)
        self.empty_label.setParent(None)

        if not visible:
            msg = ("No cameras yet.\nClick “＋ Add camera” or “Bulk add / detect…” to get started." if not self.cameras
                   else "All cameras are hidden.\nTick them in the sidebar to show them.")
            self.empty_label.setText(msg)
            self.grid.addWidget(self.empty_label, 0, 0)
        else:
            for i, cam in enumerate(visible):
                tile = self.tiles.get(cam.id)
                if tile is None:
                    tile = VideoTile(cam)
                    tile.doubleClicked.connect(self._toggle_solo)
                    tile.selected.connect(self._select)
                    tile.contextRequested.connect(self._tile_menu)
                    self.tiles[cam.id] = tile
                tile.cam = cam
                tile.keep_aspect = self.settings.keep_aspect
                tile.show_overlay = self.settings.show_overlay
                tile.is_selected = cam.id == self.selected_id
                self.grid.addWidget(tile, i // cols, i % cols)
                tile.show()
                if cam.id not in self.workers:
                    w = StreamWorker(cam, self.settings.max_fps, self.clip_service, self.settings.clip_interval_ms)
                    tile.attach(w)
                    self.workers[cam.id] = w
                    w.start()
            for r in range(rows):
                self.grid.setRowStretch(r, 1)
            for c in range(cols):
                self.grid.setColumnStretch(c, 1)
            # keep empty cells from collapsing
            for i in range(len(visible), rows * cols):
                filler = QWidget()
                filler.setStyleSheet("background:#111215;")
                self._fillers.append(filler)
                self.grid.addWidget(filler, i // cols, i % cols)

        self.page_label.setText(" single view " if self.solo_id else f" {self.page + 1}/{pages} ")
        multi = pages > 1 and not self.solo_id
        self.prev_act.setEnabled(multi)
        self.next_act.setEnabled(multi)
        self._update_status()

    def _restart_stream(self, cid):
        tile = self.tiles.get(cid)
        if tile:
            tile.detach()
            self.workers.pop(cid, None)
            tile.setParent(None)
            tile.deleteLater()
            del self.tiles[cid]
        self.refresh_grid()

    # ---------------- actions
    def _cam(self, cid):
        return next((c for c in self.cameras if c.id == cid), None)

    def _select(self, cid):
        self.selected_id = cid
        for tid, t in self.tiles.items():
            sel = tid == cid
            if t.is_selected != sel:
                t.is_selected = sel
                t.update()
        for i in range(self.cam_list.count()):
            it = self.cam_list.item(i)
            if it.data(Qt.ItemDataRole.UserRole) == cid and self.cam_list.currentItem() is not it:
                self.cam_list.blockSignals(True)
                self.cam_list.setCurrentItem(it)
                self.cam_list.blockSignals(False)

    def add_camera(self):
        dlg = CameraDialog(self)
        if dlg.exec():
            cam = dlg.camera()
            self.cameras.append(cam)
            self.selected_id = cam.id
            self._save()
            self._populate_list()
            self.refresh_grid()

    def bulk_add(self):
        existing = set()
        for c in self.cameras:
            try:
                existing.add(urlsplit(c.url).hostname or c.url)
            except ValueError:
                pass
        dlg = BulkAddDialog(existing, self)
        if dlg.exec():
            new = dlg.cameras()
            if not new:
                return
            self.cameras.extend(new)
            self._save()
            self._populate_list()
            self.refresh_grid()
            self.statusBar().showMessage(f"Added {len(new)} camera(s).", 6000)

    def edit_camera(self, cid):
        cam = self._cam(cid)
        if not cam:
            QMessageBox.information(self, APP_NAME, "Select a camera first.")
            return
        dlg = CameraDialog(self, cam)
        if dlg.exec():
            new = dlg.camera()
            idx = self.cameras.index(cam)
            self.cameras[idx] = new
            self._save()
            self._populate_list()
            self._restart_stream(cid)
            if cid in self.tiles:
                self.tiles[cid].cam = new
                self.tiles[cid].update()

    def remove_camera(self, cid):
        cam = self._cam(cid)
        if not cam:
            QMessageBox.information(self, APP_NAME, "Select a camera first.")
            return
        if QMessageBox.question(self, APP_NAME, f"Remove “{cam.name}”?") != QMessageBox.StandardButton.Yes:
            return
        self.cameras.remove(cam)
        if self.solo_id == cid:
            self.solo_id = None
        self.selected_id = None
        self._save()
        self._populate_list()
        self.refresh_grid()

    def _toggle_solo(self, cid):
        self.solo_id = None if self.solo_id else cid
        self.refresh_grid()

    def _escape(self):
        if self.solo_id:
            self.solo_id = None
            self.refresh_grid()
        elif self.isFullScreen():
            self.toggle_fullscreen()

    def _layout_changed(self, text):
        self.settings.layout = text
        self.page = 0
        self.solo_id = None
        self._save()
        self.refresh_grid()

    def _change_page(self, delta):
        _, _, _, pages = self._visible_cameras()
        self.page = (self.page + delta) % pages
        self.refresh_grid()

    def _tile_menu(self, cid, pos):
        cam = self._cam(cid)
        m = QMenu(self)
        m.addAction("Single view" if not self.solo_id else "Back to grid", lambda: self._toggle_solo(cid))
        m.addAction("Snapshot", lambda: self._snapshot(cid, notify=True))
        m.addAction("Reconnect", lambda: self._restart_stream(cid))
        if cam is not None:
            m.addSeparator()
            auto_act = m.addAction("Auto-capture containers (CLIP)")
            auto_act.setCheckable(True)
            auto_act.setChecked(cam.auto_capture)
            auto_act.toggled.connect(lambda on: self._toggle_cam_auto_capture(cid, on))
            m.addAction("Set empty baseline (now)", lambda: self._set_empty_baseline(cid))
            m.addAction("Save as container reference", lambda: self._save_container_ref(cid))
            m.addAction("Reset CLIP baseline", lambda: self._reset_clip_baseline(cid))
        m.addSeparator()
        m.addAction("Edit…", lambda: self.edit_camera(cid))
        m.addAction("Hide from grid", lambda: self._hide(cid))
        m.addAction("Remove…", lambda: self.remove_camera(cid))
        m.exec(pos)

    def _hide(self, cid):
        cam = self._cam(cid)
        if cam:
            cam.enabled = False
            if self.solo_id == cid:
                self.solo_id = None
            self._save()
            self._populate_list()
            self.refresh_grid()

    def _snapshot(self, cid, notify=False):
        w = self.workers.get(cid)
        cam = self._cam(cid)
        frame = w.snapshot() if w else None
        if frame is None or cam is None:
            if notify:
                self.statusBar().showMessage("No frame available yet for that camera.", 4000)
            return None
        folder = Path(self.settings.snapshot_dir)
        folder.mkdir(parents=True, exist_ok=True)
        safe = "".join(ch if ch.isalnum() or ch in "-_ " else "_" for ch in cam.name).strip() or "camera"
        path = folder / f"{safe}_{datetime.now():%Y%m%d_%H%M%S}.jpg"
        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if notify:
            self.statusBar().showMessage(f"Saved {path}", 6000)
        return path

    def snapshot_selected(self):
        cid = self.selected_id or self.solo_id
        if not cid or cid not in self.workers:
            self.statusBar().showMessage("Click a tile to select a camera first.", 4000)
            return
        self._snapshot(cid, notify=True)

    def snapshot_all(self):
        saved = [p for p in (self._snapshot(cid) for cid in list(self.workers)) if p]
        self.statusBar().showMessage(
            f"Saved {len(saved)} snapshot(s) to {self.settings.snapshot_dir}" if saved
            else "No frames available yet.", 6000)

    def reconnect_all(self):
        for cid in list(self.tiles):
            t = self.tiles.pop(cid)
            t.detach()
            t.setParent(None)
            t.deleteLater()
        self.workers.clear()
        self.refresh_grid()

    def toggle_sidebar(self):
        self.settings.show_sidebar = not self.sidebar.isVisible()
        self.sidebar.setVisible(self.settings.show_sidebar)
        self._save()

    def toggle_fullscreen(self):
        if self.isFullScreen():
            self.showNormal()
            for tb in self.findChildren(QToolBar):
                tb.setVisible(True)
            self.statusBar().setVisible(True)
            self.sidebar.setVisible(self.settings.show_sidebar)
        else:
            for tb in self.findChildren(QToolBar):
                tb.setVisible(False)
            self.statusBar().setVisible(False)
            self.sidebar.setVisible(False)
            self.showFullScreen()

    def open_settings(self):
        dlg = SettingsDialog(self.settings, self)
        if dlg.exec():
            old_fps = self.settings.max_fps
            dlg.apply_to(self.settings)
            self._save()
            self.clip_act.blockSignals(True)
            self.clip_act.setChecked(self.settings.clip_enabled)
            self.clip_act.blockSignals(False)
            self.clip_service.reload_config()
            for w in self.workers.values():
                if self.settings.max_fps != old_fps:
                    w.max_fps = self.settings.max_fps
                w.clip_interval_ms = max(100, self.settings.clip_interval_ms)
            for t in self.tiles.values():
                t.keep_aspect = self.settings.keep_aspect
                t.show_overlay = self.settings.show_overlay
                if not self.settings.clip_enabled:
                    t.set_clip_state("", 0.0, "")
                t.update()
            self._update_status()

    # ---------------- CLIP container capture callbacks
    def _toggle_clip_capture(self, enabled: bool):
        self.settings.clip_enabled = enabled
        self._save()
        if not enabled:
            for t in self.tiles.values():
                t.set_clip_state("", 0.0, "")
        self._update_status()

    def _toggle_cam_auto_capture(self, cid: str, enabled: bool):
        cam = self._cam(cid)
        if cam:
            cam.auto_capture = enabled
            self._save()
            if cid in self.tiles and not enabled:
                self.tiles[cid].set_clip_state("", 0.0, "")

    def _set_empty_baseline(self, cid: str):
        w = self.workers.get(cid)
        frame = w.snapshot() if w else None
        if frame is None:
            self.statusBar().showMessage("No frame available yet to set empty baseline.", 4000)
            return
        if self.clip_service.set_empty_baseline(cid, frame):
            self.statusBar().showMessage("Empty gate baseline updated for camera.", 5000)
        else:
            self.statusBar().showMessage("CLIP model is not loaded.", 5000)

    def _save_container_ref(self, cid: str):
        w = self.workers.get(cid)
        cam = self._cam(cid)
        frame = w.snapshot() if w else None
        if frame is None or cam is None:
            self.statusBar().showMessage("No frame available yet to save as reference.", 4000)
            return
        path = self.clip_service.save_container_reference(cam.name, frame)
        pos_cnt, _ = self.clip_service.ref_counts()
        self.statusBar().showMessage(f"Saved container reference ({pos_cnt} total): {path}", 6000)

    def _reset_clip_baseline(self, cid: str):
        self.clip_service.reset_baseline(cid)
        self.statusBar().showMessage("CLIP baseline reset; re-learning from live stream.", 4000)

    def _on_clip_model_status(self, ready: bool, msg: str):
        self._clip_status_text = msg if ready else f"CLIP error: {msg}"
        self._update_status()
        if not ready and self.settings.clip_enabled:
            self.statusBar().showMessage(f"Container CLIP model unavailable: {msg}", 8000)

    def _on_clip_camera_state(self, cid: str, state: str, score: float, detail: str):
        tile = self.tiles.get(cid)
        if tile and self.settings.clip_enabled and tile.cam.auto_capture:
            tile.set_clip_state(state, score, detail)

    def _on_container_captured(self, cid: str, saved_path: str, score: float):
        self._captured_count += 1
        tile = self.tiles.get(cid)
        if tile:
            tile.flash_captured()
        cam = self._cam(cid)
        name = cam.name if cam else cid
        self.statusBar().showMessage(
            f"[{name}] Container captured (score {score:.2f}) -> {saved_path}", 6000
        )
        self._update_status()

    def _update_status(self):
        live = sum(1 for t in self.tiles.values() if t._state == "live")
        shown = sum(1 for c in self.cameras if c.enabled)
        clip_label = (
            f"{self._clip_status_text} · {self._captured_count} captured"
            if self.settings.clip_enabled
            else "CLIP: paused"
        )
        self.stats_label.setText(
            f"{len(self.cameras)} cameras · {shown} enabled · {len(self.tiles)} streaming · {live} live · {clip_label}  ")

    def _save(self):
        try:
            save_config(self.settings, self.cameras)
        except OSError as exc:
            self.statusBar().showMessage(f"Could not save config: {exc}", 6000)

    def closeEvent(self, e):
        self._save()
        self.clip_service.stop()
        for t in self.tiles.values():
            t.detach()          # threads are daemons; they exit with the process
        super().closeEvent(e)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    win = MainWindow()
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()