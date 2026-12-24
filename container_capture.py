#!/usr/bin/env python3
"""
OpenCV Container Capture
------------------------
Monitors camera feed(s) (webcam, RTSP stream, or video file) using OpenCV.
When a container enters the feed, captures the full-resolution frame stamped
with the current date and timestamp.

Usage examples:
    python container_capture.py --source 0
    python container_capture.py --source rtsp://user:pass@192.168.1.10:554/Streaming/Channels/101
    python container_capture.py --source gate_video.mp4 --no-display
    python container_capture.py --from-config
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import quote, urlsplit, urlunsplit

os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")
import cv2  # noqa: E402
import numpy as np  # noqa: E402


RTSP_VIEWER_CONFIG = Path.home() / ".rtsp_grid_viewer.json"
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent / "container_images"
ROTATIONS = {
    90: cv2.ROTATE_90_CLOCKWISE,
    180: cv2.ROTATE_180,
    270: cv2.ROTATE_90_COUNTERCLOCKWISE,
}


@dataclass
class CameraFeed:
    name: str
    source: str | int
    transport: str = "tcp"
    rotation: int = 0


def inject_credentials(url: str, user: str, pwd: str) -> str:
    if not user:
        return url
    parts = urlsplit(url)
    if parts.scheme.lower() not in ("rtsp", "rtsps", "http", "https") or not parts.netloc:
        return url
    if "@" in parts.netloc:
        return url
    cred = quote(user, safe="")
    if pwd:
        cred += ":" + quote(pwd, safe="")
    return urlunsplit(parts._replace(netloc=f"{cred}@{parts.netloc}"))


def load_feeds_from_viewer_config(config_path: Path = RTSP_VIEWER_CONFIG) -> list[CameraFeed]:
    """Load enabled cameras from ~/.rtsp_grid_viewer.json if present."""
    if not config_path.exists():
        return []
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"[WARN] Could not read {config_path}: {exc}", file=sys.stderr)
        return []

    feeds: list[CameraFeed] = []
    for idx, cam in enumerate(data.get("cameras", []), start=1):
        if not cam.get("enabled", True):
            continue
        raw_url = str(cam.get("url", "")).strip()
        if not raw_url:
            continue
        source: str | int = int(raw_url) if raw_url.isdigit() else inject_credentials(
            raw_url, str(cam.get("username", "")), str(cam.get("password", ""))
        )
        feeds.append(
            CameraFeed(
                name=str(cam.get("name") or f"cam_{idx}"),
                source=source,
                transport=str(cam.get("transport", "tcp")).lower() or "tcp",
                rotation=int(cam.get("rotation", 0)),
            )
        )
    return feeds


def parse_source(raw: str, index: int) -> CameraFeed:
    val = raw.strip()
    if val.isdigit():
        return CameraFeed(name=f"cam_{val}", source=int(val))
    name = f"cam_{index}"
    if "://" not in val:
        stem = Path(val).stem
        if stem:
            name = stem
    return CameraFeed(name=name, source=val)


def parse_roi(roi_str: str | None) -> tuple[float, float, float, float]:
    if not roi_str:
        return (0.0, 0.0, 1.0, 1.0)
    parts = [float(p.strip()) for p in roi_str.split(",")]
    if len(parts) != 4:
        raise ValueError("ROI must have 4 comma-separated normalized values: x1,y1,x2,y2")
    x1, y1, x2, y2 = parts
    if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
        raise ValueError("ROI coordinates must satisfy 0 <= x1 < x2 <= 1 and 0 <= y1 < y2 <= 1")
    return (x1, y1, x2, y2)


def open_video_capture(source: str | int, transport: str = "tcp", timeout_ms: int = 8000) -> cv2.VideoCapture:
    if isinstance(source, int):
        return cv2.VideoCapture(source)

    is_stream = "://" in str(source)
    if not is_stream:
        return cv2.VideoCapture(str(source))

    os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = f"rtsp_transport;{transport}"
    params: list[int] = []
    for prop_name, ms in (
        ("CAP_PROP_OPEN_TIMEOUT_MSEC", timeout_ms),
        ("CAP_PROP_READ_TIMEOUT_MSEC", max(timeout_ms, 60_000)),
    ):
        if hasattr(cv2, prop_name):
            params.extend([getattr(cv2, prop_name), ms])
    try:
        cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG, params)
    except Exception:
        cap = cv2.VideoCapture(str(source), cv2.CAP_FFMPEG)
    try:
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    except Exception:
        pass
    return cap


def stamp_datetime(
    frame: np.ndarray,
    captured_at: datetime,
    camera_name: str | None = None,
) -> np.ndarray:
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


def sanitize_name(name: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in name).strip("_")
    return cleaned or "camera"


class ContainerDetector:
    """
    OpenCV background-subtraction + contour-geometry detector for containers.

    States:
        WARMUP    -> builds initial background model for `warmup_frames`
        IDLE      -> monitors for large rectangular foreground objects
        ENTERING  -> confirms presence and waits up to `settle_frames` to pick peak frame
        PRESENT   -> freezes background learning while container remains in view
    """

    def __init__(
        self,
        roi: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0),
        min_area_ratio: float = 0.10,
        min_extent: float = 0.35,
        min_width_ratio: float = 0.15,
        min_height_ratio: float = 0.12,
        warmup_frames: int = 25,
        confirm_frames: int = 3,
        settle_frames: int = 15,
        max_settle_frames: int = 75,
        exit_frames: int = 12,
        cooldown_sec: float = 3.0,
        var_threshold: float = 36.0,
        every_frame: bool = True,
    ):
        self.roi = roi
        self.min_area_ratio = min_area_ratio
        self.min_extent = min_extent
        self.min_width_ratio = min_width_ratio
        self.min_height_ratio = min_height_ratio
        self.warmup_frames = max(1, warmup_frames)
        self.confirm_frames = max(1, confirm_frames)
        self.settle_frames = max(1, settle_frames)
        self.max_settle_frames = max(self.settle_frames, max_settle_frames)
        self.exit_frames = max(1, exit_frames)
        self.cooldown_sec = max(0.0, cooldown_sec)
        self.var_threshold = var_threshold
        self.every_frame = every_frame

        self._open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._close_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (11, 11))
        self._dilate_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        self.reset()

    def reset(self):
        self._bg = cv2.createBackgroundSubtractorMOG2(
            history=500, varThreshold=self.var_threshold, detectShadows=True
        )
        self.state = "WARMUP"
        self._frame_count = 0
        self._confirm_streak = 0
        self._clear_streak = 0
        self._settle_count = 0
        self._since_peak = 0
        self._enter_miss = 0
        self._last_capture_ts: float | None = None
        self._best_frame: np.ndarray | None = None
        self._best_area = 0.0
        self._best_box: tuple[int, int, int, int] | None = None
        self._best_time: datetime | None = None

    def _roi_pixels(self, frame_shape: tuple[int, ...]) -> tuple[int, int, int, int]:
        h, w = frame_shape[:2]
        x1 = int(self.roi[0] * w)
        y1 = int(self.roi[1] * h)
        x2 = int(self.roi[2] * w)
        y2 = int(self.roi[3] * h)
        return x1, y1, max(x1 + 1, x2), max(y1 + 1, y2)

    def _detect_candidate(
        self, frame: np.ndarray, learn_rate: float
    ) -> tuple[bool, float, tuple[int, int, int, int] | None]:
        rx1, ry1, rx2, ry2 = self._roi_pixels(frame.shape)
        roi_crop = frame[ry1:ry2, rx1:rx2]
        rh, rw = roi_crop.shape[:2]

        proc_w = min(640, rw)
        scale = proc_w / float(rw)
        proc_h = max(1, int(round(rh * scale)))
        small = cv2.resize(roi_crop, (proc_w, proc_h), interpolation=cv2.INTER_AREA)
        blur = cv2.GaussianBlur(small, (7, 7), 0)

        fg_mask = self._bg.apply(blur, learningRate=learn_rate)
        # Keep only strong foreground (exclude MOG2 shadow value 127)
        _, binary = cv2.threshold(fg_mask, 200, 255, cv2.THRESH_BINARY)
        binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, self._open_kernel)
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, self._close_kernel)
        binary = cv2.dilate(binary, self._dilate_kernel, iterations=1)

        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        roi_area = float(proc_w * proc_h)
        min_area = self.min_area_ratio * roi_area

        best_area = 0.0
        best_box: tuple[int, int, int, int] | None = None

        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < min_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            if bw < self.min_width_ratio * proc_w or bh < self.min_height_ratio * proc_h:
                continue
            extent = area / float(bw * bh)
            if extent < self.min_extent:
                continue
            if area > best_area:
                best_area = area
                # Map box back to full-frame coordinates
                fx = rx1 + int(bx / scale)
                fy = ry1 + int(by / scale)
                fw = int(bw / scale)
                fh = int(bh / scale)
                best_box = (fx, fy, fw, fh)

        return (best_box is not None, best_area / roi_area if best_box else 0.0, best_box)

    def process(
        self, frame: np.ndarray, now_mono: float | None = None
    ) -> tuple[np.ndarray | None, datetime | None, tuple[int, int, int, int] | None, str]:
        """
        Process one frame.

        Returns:
            (captured_frame, capture_datetime, active_bbox, state)
        """
        if now_mono is None:
            now_mono = time.monotonic()

        self._frame_count += 1

        if self.state == "WARMUP":
            self._detect_candidate(frame, learn_rate=0.05)
            if self._frame_count >= self.warmup_frames:
                self.state = "IDLE"
            return None, None, None, self.state

        if self.state == "IDLE":
            found, area_ratio, box = self._detect_candidate(frame, learn_rate=0.004)
            cooldown_ok = (
                self._last_capture_ts is None
                or (now_mono - self._last_capture_ts) >= self.cooldown_sec
            )
            if found and cooldown_ok:
                self._confirm_streak += 1
                if self._confirm_streak >= self.confirm_frames:
                    if self.every_frame:
                        self.state = "PRESENT"
                        self._confirm_streak = 0
                        self._clear_streak = 0
                        self._last_capture_ts = now_mono
                        return frame.copy(), datetime.now(), box, self.state
                    self.state = "ENTERING"
                    self._settle_count = 1
                    self._since_peak = 0
                    self._enter_miss = 0
                    self._best_frame = frame.copy()
                    self._best_area = area_ratio
                    self._best_box = box
                    self._best_time = datetime.now()
                    if self.settle_frames <= 1:
                        return self._finalize_capture(now_mono)
            else:
                self._confirm_streak = 0
            return None, None, box if found else None, self.state

        if self.state == "ENTERING":
            # Freeze background model while container is entering/present
            found, area_ratio, box = self._detect_candidate(frame, learn_rate=0.0)
            self._settle_count += 1
            if found:
                self._enter_miss = 0
                if area_ratio > self._best_area:
                    self._best_frame = frame.copy()
                    self._best_area = area_ratio
                    self._best_box = box
                    self._best_time = datetime.now()
                    self._since_peak = 0
                else:
                    self._since_peak += 1
            else:
                self._enter_miss += 1
                self._since_peak += 1

            if (
                self._since_peak >= self.settle_frames
                or self._settle_count >= self.max_settle_frames
                or self._enter_miss >= 4
            ):
                return self._finalize_capture(now_mono)
            return None, None, box or self._best_box, self.state

        # self.state == "PRESENT"
        found, _, box = self._detect_candidate(frame, learn_rate=0.0)
        if not found:
            self._clear_streak += 1
            if self._clear_streak >= self.exit_frames:
                self.state = "IDLE"
                self._confirm_streak = 0
                self._clear_streak = 0
            return None, None, None, self.state

        self._clear_streak = 0
        if self.every_frame:
            self._last_capture_ts = now_mono
            return frame.copy(), datetime.now(), box, self.state
        return None, None, box, self.state

    def _finalize_capture(
        self, now_mono: float
    ) -> tuple[np.ndarray | None, datetime | None, tuple[int, int, int, int] | None, str]:
        cap_frame = self._best_frame
        cap_time = self._best_time or datetime.now()
        cap_box = self._best_box

        self._best_frame = None
        self._best_area = 0.0
        self._best_box = None
        self._best_time = None
        self._confirm_streak = 0
        self._clear_streak = 0
        self._last_capture_ts = now_mono
        self.state = "PRESENT"
        return cap_frame, cap_time, cap_box, self.state


def save_capture(
    frame: np.ndarray,
    captured_at: datetime,
    output_dir: Path,
    camera_name: str | None = None,
    include_camera_on_image: bool = False,
    bbox: tuple[int, int, int, int] | None = None,
    draw_box: bool = False,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    img = frame.copy()
    if draw_box and bbox is not None:
        x, y, w, h = bbox
        cv2.rectangle(img, (x, y), (x + w, y + h), (0, 220, 0), 3)

    img = stamp_datetime(
        img,
        captured_at,
        camera_name=camera_name if include_camera_on_image else None,
    )
    prefix = f"{sanitize_name(camera_name)}_" if camera_name else ""
    ms = captured_at.microsecond // 1000
    filename = f"{prefix}container_{captured_at:%Y%m%d_%H%M%S}_{ms:03d}.jpg"
    out_path = output_dir / filename
    if out_path.exists():
        seq = 1
        while True:
            candidate = output_dir / f"{prefix}container_{captured_at:%Y%m%d_%H%M%S}_{ms:03d}_{seq:02d}.jpg"
            if not candidate.exists():
                out_path = candidate
                break
            seq += 1
    cv2.imwrite(str(out_path), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    return out_path


def run_feed(
    feed: CameraFeed,
    detector: ContainerDetector,
    output_dir: Path,
    show: bool,
    multi_cam: bool,
    draw_box: bool,
    stop_event: threading.Event,
    loop_video: bool = False,
):
    is_live = isinstance(feed.source, int) or "://" in str(feed.source)
    window_name = f"Container Capture - {feed.name}"
    backoff = 1.0
    captures = 0

    while not stop_event.is_set():
        cap = open_video_capture(feed.source, feed.transport)
        if not cap.isOpened():
            cap.release()
            if not is_live:
                print(f"[ERROR] Cannot open video source: {feed.source}", file=sys.stderr)
                break
            print(f"[{feed.name}] Cannot open stream, retrying in {backoff:.0f}s...")
            stop_event.wait(backoff)
            backoff = min(backoff * 2, 30.0)
            continue

        backoff = 1.0
        print(f"[{feed.name}] Connected to {feed.source}")
        fails = 0
        file_fps = cap.get(cv2.CAP_PROP_FPS) if not is_live else 0.0
        if not file_fps or file_fps <= 0:
            file_fps = 25.0
        frame_idx = 0

        while not stop_event.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                if not is_live:
                    if loop_video:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        detector.reset()
                        frame_idx = 0
                        continue
                    break
                fails += 1
                if fails >= 25:
                    print(f"[{feed.name}] Stream lost, reconnecting...")
                    break
                time.sleep(0.05)
                continue

            fails = 0
            frame_idx += 1
            rot = ROTATIONS.get(feed.rotation)
            if rot is not None:
                frame = cv2.rotate(frame, rot)

            stream_mono = None if is_live else (frame_idx / file_fps)
            cap_frame, cap_time, bbox, state = detector.process(frame, now_mono=stream_mono)
            if cap_frame is not None and cap_time is not None:
                saved_path = save_capture(
                    cap_frame,
                    cap_time,
                    output_dir=output_dir,
                    camera_name=feed.name if multi_cam else None,
                    include_camera_on_image=multi_cam,
                    bbox=bbox,
                    draw_box=draw_box,
                )
                captures += 1
                print(
                    f"[{feed.name}] Container captured at "
                    f"{cap_time:%Y-%m-%d %H:%M:%S} -> {saved_path}"
                )

            if show:
                preview = frame.copy()
                rx1, ry1, rx2, ry2 = detector._roi_pixels(preview.shape)
                if detector.roi != (0.0, 0.0, 1.0, 1.0):
                    cv2.rectangle(preview, (rx1, ry1), (rx2, ry2), (255, 200, 0), 2)
                if bbox is not None:
                    bx, by, bw, bh = bbox
                    color = (0, 220, 0) if state in ("ENTERING", "PRESENT") else (0, 200, 255)
                    cv2.rectangle(preview, (bx, by), (bx + bw, by + bh), color, 2)

                preview = stamp_datetime(preview, datetime.now(), camera_name=feed.name)
                cv2.putText(
                    preview,
                    f"State: {state} | Captures: {captures}",
                    (16, 32),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.75,
                    (0, 255, 180),
                    2,
                    cv2.LINE_AA,
                )
                ph, pw = preview.shape[:2]
                if pw > 1280:
                    scale = 1280.0 / pw
                    preview = cv2.resize(preview, (1280, int(ph * scale)))
                cv2.imshow(window_name, preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):  # q or Esc
                    stop_event.set()
                    break
                if key == ord("s"):
                    now = datetime.now()
                    saved_path = save_capture(
                        frame,
                        now,
                        output_dir=output_dir,
                        camera_name=feed.name if multi_cam else None,
                        include_camera_on_image=multi_cam,
                    )
                    captures += 1
                    print(f"[{feed.name}] Manual snapshot -> {saved_path}")
                if key == ord("r"):
                    detector.reset()
                    print(f"[{feed.name}] Background model reset")

        cap.release()
        if not is_live:
            break

    if show:
        try:
            cv2.destroyWindow(window_name)
        except cv2.error:
            pass


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Capture frames with date & timestamp whenever a container enters the camera feed."
    )
    p.add_argument(
        "-s",
        "--source",
        action="append",
        help="Camera index (e.g. 0), RTSP URL, or video file path. Repeat for multiple feeds.",
    )
    p.add_argument(
        "--from-config",
        action="store_true",
        help="Load enabled cameras from ~/.rtsp_grid_viewer.json",
    )
    p.add_argument(
        "-o",
        "--output",
        default=str(DEFAULT_OUTPUT_DIR),
        help="Directory where captured images are saved (default: container_images next to script).",
    )
    p.add_argument(
        "--roi",
        default=None,
        help="Normalized detection region x1,y1,x2,y2 (e.g. 0.1,0.2,0.9,0.95).",
    )
    p.add_argument(
        "--min-area",
        type=float,
        default=0.10,
        help="Minimum container area ratio of ROI (0.01-0.95, default: 0.10).",
    )
    p.add_argument(
        "--min-extent",
        type=float,
        default=0.35,
        help="Minimum rectangular solidity ratio area/(w*h) (default: 0.35).",
    )
    p.add_argument(
        "--warmup",
        type=int,
        default=25,
        help="Initial frames used to learn empty background (default: 25).",
    )
    p.add_argument(
        "--confirm-frames",
        type=int,
        default=3,
        help="Consecutive frames required to confirm a container (default: 3).",
    )
    p.add_argument(
        "--settle-frames",
        type=int,
        default=15,
        help="Frames to wait after peak area to capture the fullest container view (default: 15).",
    )
    p.add_argument(
        "--exit-frames",
        type=int,
        default=12,
        help="Clear frames before resetting for the next container (default: 12).",
    )
    p.add_argument(
        "--cooldown",
        type=float,
        default=3.0,
        help="Minimum seconds between consecutive captures (default: 3.0).",
    )
    p.add_argument(
        "--peak-only",
        action="store_true",
        help="Capture only a single peak-area frame per container instead of every detected frame.",
    )
    p.add_argument(
        "--draw-box",
        action="store_true",
        help="Also draw the detection bounding box on saved images.",
    )
    p.add_argument(
        "--no-display",
        action="store_true",
        help="Run headless without opening OpenCV preview windows.",
    )
    p.add_argument(
        "--loop",
        action="store_true",
        help="Loop local video file sources.",
    )
    return p


def main() -> int:
    args = build_arg_parser().parse_args()
    roi = parse_roi(args.roi)

    feeds: list[CameraFeed] = []
    if args.from_config:
        feeds.extend(load_feeds_from_viewer_config())
    if args.source:
        for idx, raw in enumerate(args.source, start=1):
            feeds.append(parse_source(raw, idx))

    if not feeds:
        if not args.from_config:
            cfg_feeds = load_feeds_from_viewer_config()
            if cfg_feeds:
                feeds = cfg_feeds
        if not feeds:
            feeds = [CameraFeed(name="cam_0", source=0)]

    output_dir = Path(args.output)
    multi_cam = len(feeds) > 1
    show = not args.no_display

    if show and multi_cam:
        print(
            "[INFO] Multiple feeds active: running preview in single-threaded window mode is not supported "
            "across threads on all platforms; use --no-display for headless multi-camera monitoring."
        )

    stop_event = threading.Event()

    def make_detector() -> ContainerDetector:
        return ContainerDetector(
            roi=roi,
            min_area_ratio=args.min_area,
            min_extent=args.min_extent,
            warmup_frames=args.warmup,
            confirm_frames=args.confirm_frames,
            settle_frames=args.settle_frames,
            exit_frames=args.exit_frames,
            cooldown_sec=args.cooldown,
            every_frame=not args.peak_only,
        )

    try:
        if len(feeds) == 1:
            run_feed(
                feeds[0],
                make_detector(),
                output_dir=output_dir,
                show=show,
                multi_cam=False,
                draw_box=args.draw_box,
                stop_event=stop_event,
                loop_video=args.loop,
            )
        else:
            threads: list[threading.Thread] = []
            for feed in feeds:
                t = threading.Thread(
                    target=run_feed,
                    args=(feed, make_detector(), output_dir, False, True, args.draw_box, stop_event, args.loop),
                    daemon=True,
                )
                t.start()
                threads.append(t)
            while any(t.is_alive() for t in threads):
                time.sleep(0.3)
    except KeyboardInterrupt:
        stop_event.set()
    finally:
        for t in locals().get("threads", []):
            t.join(timeout=2.0)
        if show and not multi_cam:
            cv2.destroyAllWindows()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
