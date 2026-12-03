"""Computer Vision, screen capture, template store, and OCR verification utilities."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import json
import logging
from pathlib import Path
import sys
from typing import Callable, Optional, Sequence
import cv2
import mss
from mss.exception import ScreenShotError
import numpy as np

from models import MatchResult, OCRToken, Rect, VisionConfig

logger = logging.getLogger(__name__)

OCRBackend = Callable[[np.ndarray], list[OCRToken]]

_HIGHGUI_CACHE: Optional[bool] = None


def has_cv2_highgui() -> bool:
    """Return True if OpenCV was built with GUI window support (imshow/selectROI)."""
    global _HIGHGUI_CACHE
    if _HIGHGUI_CACHE is not None:
        return _HIGHGUI_CACHE
    try:
        cv2.destroyAllWindows()
        _HIGHGUI_CACHE = True
    except cv2.error:
        _HIGHGUI_CACHE = False
    return _HIGHGUI_CACHE


def safe_destroy_windows() -> None:
    """Safely close OpenCV GUI windows without crashing on headless OpenCV wheels."""
    if not has_cv2_highgui():
        return
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass


def _create_mss() -> object:
    factory = getattr(mss, "MSS", None) or mss.mss
    return factory()


class ScreenCapturer:
    """Fast DPI-aware screen region capturer backed by mss with PIL/Win32 fallbacks."""

    def __init__(self) -> None:
        self._sct = _create_mss()

    def _grab_mss(self, region: Rect) -> np.ndarray:
        shot = self._sct.grab(region.to_mss_monitor())
        bgra = np.asarray(shot, dtype=np.uint8)
        return np.ascontiguousarray(bgra[:, :, :3])

    @staticmethod
    def _grab_pil(region: Rect) -> np.ndarray:
        from PIL import ImageGrab

        img = ImageGrab.grab(
            bbox=(region.left, region.top, region.right, region.bottom),
            all_screens=True,
        )
        rgb = np.asarray(img, dtype=np.uint8)
        return np.ascontiguousarray(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))

    @staticmethod
    def _grab_win32_srccopy(region: Rect) -> np.ndarray:
        """Capture using GDI BitBlt with SRCCOPY only (avoids CAPTUREBLT WinError 6)."""
        if sys.platform != "win32":
            raise RuntimeError("Win32 GDI fallback is only available on Windows.")

        class BITMAPINFOHEADER(ctypes.Structure):
            _fields_ = [
                ("biSize", wintypes.DWORD),
                ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG),
                ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD),
                ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD),
                ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG),
                ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD),
            ]

        user32 = ctypes.windll.user32
        gdi32 = ctypes.windll.gdi32
        SRCCOPY = 0x00CC0020
        DIB_RGB_COLORS = 0

        w, h = region.width, region.height
        srcdc = user32.GetDC(None)
        if not srcdc:
            raise OSError("GetDC(None) failed")
        memdc = gdi32.CreateCompatibleDC(srcdc)
        hbmp = gdi32.CreateCompatibleBitmap(srcdc, w, h)
        old_obj = gdi32.SelectObject(memdc, hbmp) if memdc and hbmp else None
        try:
            if not memdc or not hbmp:
                raise OSError("CreateCompatibleDC/Bitmap failed")
            if not gdi32.BitBlt(memdc, 0, 0, w, h, srcdc, region.left, region.top, SRCCOPY):
                raise ctypes.WinError()

            bmi = BITMAPINFOHEADER()
            bmi.biSize = ctypes.sizeof(BITMAPINFOHEADER)
            bmi.biWidth = w
            bmi.biHeight = -h  # top-down DIB
            bmi.biPlanes = 1
            bmi.biBitCount = 32
            bmi.biCompression = 0

            buf = np.empty((h, w, 4), dtype=np.uint8)
            lines = gdi32.GetDIBits(memdc, hbmp, 0, h, buf.ctypes.data, ctypes.byref(bmi), DIB_RGB_COLORS)
            if lines != h:
                raise OSError(f"GetDIBits returned {lines} lines, expected {h}")
            return np.ascontiguousarray(buf[:, :, :3])
        finally:
            if old_obj:
                gdi32.SelectObject(memdc, old_obj)
            if hbmp:
                gdi32.DeleteObject(hbmp)
            if memdc:
                gdi32.DeleteDC(memdc)
            user32.ReleaseDC(None, srcdc)

    def grab(self, region: Rect) -> np.ndarray:
        """Capture a screen region and return a BGR numpy array."""
        if region.width <= 0 or region.height <= 0:
            raise ValueError(f"Capture region must have positive dimensions, got {region}")
        try:
            return self._grab_mss(region)
        except (ScreenShotError, OSError) as first_err:
            logger.debug("Primary mss grab failed (%s); resetting mss handle.", first_err)
            try:
                self._sct.close()
            except Exception:
                pass
            self._sct = _create_mss()
            try:
                return self._grab_mss(region)
            except (ScreenShotError, OSError) as second_err:
                logger.debug("Retry mss grab failed (%s); falling back to PIL ImageGrab.", second_err)
                try:
                    return self._grab_pil(region)
                except Exception as pil_err:
                    logger.debug("PIL ImageGrab failed (%s); falling back to Win32 SRCCOPY.", pil_err)
                    return self._grab_win32_srccopy(region)

    def primary_monitor_rect(self) -> Rect:
        """Return primary monitor bounds in virtual screen coordinates."""
        mon = self._sct.monitors[1] if len(self._sct.monitors) > 1 else self._sct.monitors[0]
        return Rect(
            left=int(mon["left"]),
            top=int(mon["top"]),
            width=int(mon["width"]),
            height=int(mon["height"]),
        )

    def close(self) -> None:
        try:
            self._sct.close()
        except Exception:
            pass


class TemplateStore:
    """Loads/saves calibrated PNG templates and viewport ROI metadata."""

    EXPECTED_TEMPLATES = (
        "select_all_checkbox",
        "row_checkbox",
        "restore_button",
        "confirm_restore_button",
        "conflict_keep_both",
        "conflict_replace",
        "conflict_skip",
        "restoring_toast",
        "empty_bin_indicator",
    )

    def __init__(self, templates_dir: str | Path, calibration_file: str | Path) -> None:
        self.templates_dir = Path(templates_dir)
        self.calibration_file = Path(calibration_file)
        self._templates: dict[str, np.ndarray] = {}
        self.viewport_roi: Optional[Rect] = None
        self.metadata: dict[str, object] = {}

    def load(self) -> None:
        """Load PNG templates and calibration.json if present."""
        self.templates_dir.mkdir(parents=True, exist_ok=True)
        self._templates.clear()
        for png_path in sorted(self.templates_dir.glob("*.png")):
            img = cv2.imread(str(png_path), cv2.IMREAD_COLOR)
            if img is not None and img.size > 0:
                self._templates[png_path.stem] = img

        if self.calibration_file.exists():
            with self.calibration_file.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
            if isinstance(data, dict):
                self.metadata = data
                roi_raw = data.get("viewport_roi")
                if isinstance(roi_raw, dict):
                    self.viewport_roi = Rect.from_dict(roi_raw)

    def save_template(self, name: str, image: np.ndarray) -> Path:
        """Persist a BGR template image to templates/<name>.png."""
        self.templates_dir.mkdir(parents=True, exist_ok=True)
        out_path = self.templates_dir / f"{name}.png"
        if not cv2.imwrite(str(out_path), image):
            raise OSError(f"Failed to write template image to {out_path}")
        self._templates[name] = image.copy()
        return out_path

    def save_calibration(self, viewport_roi: Optional[Rect], extra: Optional[dict[str, object]] = None) -> Path:
        """Persist viewport ROI and calibration metadata to calibration.json."""
        self.calibration_file.parent.mkdir(parents=True, exist_ok=True)
        self.viewport_roi = viewport_roi
        payload: dict[str, object] = dict(self.metadata)
        payload["viewport_roi"] = viewport_roi.to_dict() if viewport_roi is not None else None
        payload["templates"] = sorted(self._templates.keys())
        if extra:
            payload.update(extra)
        self.metadata = payload
        with self.calibration_file.open("w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2)
        return self.calibration_file

    def get(self, name: str) -> Optional[np.ndarray]:
        return self._templates.get(name)

    def available_names(self) -> list[str]:
        return sorted(self._templates.keys())


def non_max_suppression(matches: Sequence[MatchResult], iou_threshold: float = 0.35) -> list[MatchResult]:
    """Suppress overlapping MatchResult boxes, keeping highest confidence matches."""
    if not matches:
        return []
    ordered = sorted(matches, key=lambda m: m.confidence, reverse=True)
    kept: list[MatchResult] = []
    for candidate in ordered:
        if all(candidate.box.iou(existing.box) <= iou_threshold for existing in kept):
            kept.append(candidate)
    return kept


class _RapidOCRAdapter:
    """Lazy wrapper around rapidocr_onnxruntime."""

    def __init__(self) -> None:
        from rapidocr_onnxruntime import RapidOCR  # type: ignore

        self._engine = RapidOCR()

    def __call__(self, image: np.ndarray) -> list[OCRToken]:
        result, _ = self._engine(image)
        if not result:
            return []
        tokens: list[OCRToken] = []
        for item in result:
            poly, text, score = item[0], str(item[1]), float(item[2])
            xs = [int(round(pt[0])) for pt in poly]
            ys = [int(round(pt[1])) for pt in poly]
            left, top = max(0, min(xs)), max(0, min(ys))
            right, bottom = max(xs), max(ys)
            tokens.append(
                OCRToken(
                    text=text,
                    box=Rect(left=left, top=top, width=max(1, right - left), height=max(1, bottom - top)),
                    confidence=score,
                )
            )
        return tokens


class _TesseractOCRAdapter:
    """Optional pytesseract fallback wrapper."""

    def __init__(self) -> None:
        import pytesseract  # type: ignore

        self._pytesseract = pytesseract

    def __call__(self, image: np.ndarray) -> list[OCRToken]:
        data = self._pytesseract.image_to_data(image, output_type=self._pytesseract.Output.DICT)
        tokens: list[OCRToken] = []
        count = len(data.get("text", []))
        for idx in range(count):
            text = str(data["text"][idx]).strip()
            if not text:
                continue
            conf_raw = float(data["conf"][idx])
            conf = max(0.0, min(1.0, conf_raw / 100.0)) if conf_raw >= 0 else 0.0
            tokens.append(
                OCRToken(
                    text=text,
                    box=Rect(
                        left=int(data["left"][idx]),
                        top=int(data["top"][idx]),
                        width=max(1, int(data["width"][idx])),
                        height=max(1, int(data["height"][idx])),
                    ),
                    confidence=conf,
                )
            )
        return tokens


class VisionEngine:
    """Multi-scale OpenCV template matching, state detection, and OCR verification."""

    def __init__(
        self,
        config: VisionConfig,
        ocr_backend: Optional[OCRBackend] = None,
    ) -> None:
        self.config = config
        self._ocr_backend = ocr_backend
        self._ocr_initialized = ocr_backend is not None
        self._ocr_warned = False

    def _ensure_ocr_backend(self) -> Optional[OCRBackend]:
        if self._ocr_initialized:
            return self._ocr_backend
        self._ocr_initialized = True
        engine_name = (self.config.ocr_engine or "none").lower()
        if engine_name == "none":
            self._ocr_backend = None
            return None
        try:
            if engine_name == "rapidocr":
                self._ocr_backend = _RapidOCRAdapter()
            elif engine_name == "pytesseract":
                self._ocr_backend = _TesseractOCRAdapter()
            else:
                logger.warning("Unknown ocr_engine %r; OCR disabled.", engine_name)
                self._ocr_backend = None
        except Exception as exc:
            if not self._ocr_warned:
                logger.warning("OCR backend %r unavailable (%s); continuing with template matching only.", engine_name, exc)
                self._ocr_warned = True
            self._ocr_backend = None
        return self._ocr_backend

    @property
    def ocr_available(self) -> bool:
        return self._ensure_ocr_backend() is not None

    def match_template(
        self,
        frame: np.ndarray,
        template_img: np.ndarray,
        threshold: Optional[float] = None,
        scales: Optional[Sequence[float]] = None,
        use_grayscale: Optional[bool] = None,
        label: str = "",
        nms_iou_threshold: Optional[float] = None,
    ) -> list[MatchResult]:
        """Run multi-scale normalized cross-correlation and NMS over a BGR frame."""
        if frame is None or frame.size == 0 or template_img is None or template_img.size == 0:
            return []

        thresh = self.config.match_threshold if threshold is None else threshold
        scale_list = self.config.scales if scales is None else scales
        gray_mode = self.config.use_grayscale if use_grayscale is None else use_grayscale
        iou_thresh = self.config.nms_iou_threshold if nms_iou_threshold is None else nms_iou_threshold

        src = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if gray_mode else frame
        tmpl_base = cv2.cvtColor(template_img, cv2.COLOR_BGR2GRAY) if gray_mode else template_img

        frame_h, frame_w = src.shape[:2]
        base_h, base_w = tmpl_base.shape[:2]

        raw_matches: list[MatchResult] = []
        for scale in scale_list:
            scaled_w = int(round(base_w * scale))
            scaled_h = int(round(base_h * scale))
            if scaled_w < 6 or scaled_h < 6 or scaled_w > frame_w or scaled_h > frame_h:
                continue

            interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
            tmpl = tmpl_base if scale == 1.0 else cv2.resize(tmpl_base, (scaled_w, scaled_h), interpolation=interp)

            # Flat templates with zero variance yield NaNs/false 0s; guard safely.
            if float(np.std(tmpl)) < 1e-3:
                continue

            heatmap = cv2.matchTemplate(src, tmpl, cv2.TM_CCOEFF_NORMED)
            ys, xs = np.where(heatmap >= thresh)
            for y, x in zip(ys.tolist(), xs.tolist()):
                conf = float(heatmap[y, x])
                raw_matches.append(
                    MatchResult(
                        label=label,
                        box=Rect(left=int(x), top=int(y), width=scaled_w, height=scaled_h),
                        confidence=conf,
                        scale=float(scale),
                    )
                )

        return non_max_suppression(raw_matches, iou_threshold=iou_thresh)

    def match_best(
        self,
        frame: np.ndarray,
        template_img: Optional[np.ndarray],
        threshold: Optional[float] = None,
        label: str = "",
    ) -> Optional[MatchResult]:
        """Return highest-confidence template match, trying scale 1.0 first for speed."""
        if template_img is None:
            return None
        scales = self.config.scales
        if 1.0 in scales and len(scales) > 1:
            fast = self.match_template(frame, template_img, threshold=threshold, scales=[1.0], label=label)
            if fast:
                return fast[0]
            remaining = [s for s in scales if s != 1.0]
            matches = self.match_template(frame, template_img, threshold=threshold, scales=remaining, label=label)
            return matches[0] if matches else None
        matches = self.match_template(frame, template_img, threshold=threshold, label=label)
        return matches[0] if matches else None

    def detect_checkboxes(
        self,
        frame: np.ndarray,
        template_img: Optional[np.ndarray],
        threshold: Optional[float] = None,
        label: str = "row_checkbox",
    ) -> list[MatchResult]:
        """Detect visible row checkboxes sorted top-to-bottom, left-to-right."""
        if template_img is None:
            return []
        thresh = self.config.checkbox_threshold if threshold is None else threshold
        matches = self.match_template(frame, template_img, threshold=thresh, label=label)
        return sorted(matches, key=lambda m: (m.box.top, m.box.left))

    def is_button_enabled(
        self,
        frame: np.ndarray,
        box: Rect,
        min_contrast_std: float = 10.0,
        min_saturation: float = 12.0,
    ) -> bool:
        """Heuristic check distinguishing enabled Fluent UI buttons from muted/disabled controls."""
        frame_bounds = Rect(0, 0, frame.shape[1], frame.shape[0])
        clipped = box.intersect(frame_bounds)
        if clipped is None or clipped.width < 4 or clipped.height < 4:
            return False
        crop = frame[clipped.top : clipped.bottom, clipped.left : clipped.right]
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        mean_sat = float(np.mean(hsv[:, :, 1]))
        gray_std = float(np.std(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)))
        return gray_std >= min_contrast_std and (mean_sat >= min_saturation or gray_std >= 22.0)

    def compute_frame_delta(self, frame_a: np.ndarray, frame_b: np.ndarray) -> float:
        """Return normalized fraction [0.0, 1.0] of pixels whose luma shifted significantly."""
        if frame_a.shape != frame_b.shape:
            return 1.0
        gray_a = cv2.cvtColor(frame_a, cv2.COLOR_BGR2GRAY)
        gray_b = cv2.cvtColor(frame_b, cv2.COLOR_BGR2GRAY)
        diff = cv2.absdiff(gray_a, gray_b)
        changed = int(np.count_nonzero(diff > 12))
        total = diff.size
        return changed / total if total > 0 else 0.0

    def extract_ocr(self, frame: np.ndarray, region: Optional[Rect] = None) -> list[OCRToken]:
        """Run OCR on the frame or a sub-region, translating boxes back to frame coordinates."""
        backend = self._ensure_ocr_backend()
        if backend is None or frame is None or frame.size == 0:
            return []

        offset_x, offset_y = 0, 0
        crop = frame
        if region is not None:
            frame_bounds = Rect(0, 0, frame.shape[1], frame.shape[0])
            clipped = region.intersect(frame_bounds)
            if clipped is None or clipped.width <= 0 or clipped.height <= 0:
                return []
            offset_x, offset_y = clipped.left, clipped.top
            crop = frame[clipped.top : clipped.bottom, clipped.left : clipped.right]

        raw_tokens = backend(crop)
        filtered: list[OCRToken] = []
        for token in raw_tokens:
            if token.confidence < self.config.ocr_min_confidence:
                continue
            filtered.append(
                OCRToken(
                    text=token.text,
                    box=token.box.offset_by(offset_x, offset_y),
                    confidence=token.confidence,
                )
            )
        return filtered

    def verify_restore_target(
        self,
        frame: np.ndarray,
        box: Rect,
        required_labels: Sequence[str],
        forbidden_labels: Sequence[str],
        allow_restore_all: bool = False,
        require_ocr_when_available: bool = True,
    ) -> tuple[bool, str]:
        """Verify matched button text is safe to click (never Delete / Empty recycle bin)."""
        frame_bounds = Rect(0, 0, frame.shape[1], frame.shape[0])
        inspect_box = box.expand(pad_x=22, pad_y=10, bounds=frame_bounds)
        tokens = self.extract_ocr(frame, region=inspect_box)
        combined = " ".join(t.text.strip().lower() for t in tokens if t.text.strip())

        if combined:
            for forbidden in forbidden_labels:
                if forbidden.lower() in combined:
                    return (False, f"Blocked forbidden label {forbidden!r} in OCR text {combined!r}")
            if not allow_restore_all and "restore all" in combined:
                return (False, f"Blocked 'Restore all' because allow_restore_all=False (OCR: {combined!r})")
            if required_labels and not any(req.lower() in combined for req in required_labels):
                return (False, f"OCR text {combined!r} missing required label {list(required_labels)}")
            return (True, f"OCR verified target: {combined!r}")

        if require_ocr_when_available and self.ocr_available:
            return (False, "OCR returned no readable label on Restore target; aborting ambiguous click")
        return (True, "Template match accepted (OCR unavailable)")

    @staticmethod
    def has_empty_bin_text(tokens: Sequence[OCRToken]) -> bool:
        joined = " ".join(t.text.lower() for t in tokens)
        markers = (
            "your recycle bin is empty",
            "recycle bin is empty",
            "no items to recycle",
            "this folder is empty",
            "no items",
        )
        return any(marker in joined for marker in markers)

    @staticmethod
    def has_restoring_text(tokens: Sequence[OCRToken]) -> bool:
        joined = " ".join(t.text.lower() for t in tokens)
        return "restoring" in joined

    @staticmethod
    def has_error_or_throttle_text(tokens: Sequence[OCRToken]) -> bool:
        joined = " ".join(t.text.lower() for t in tokens)
        markers = (
            "something went wrong",
            "try again",
            "too many requests",
            "couldn't restore",
            "could not restore",
            "throttled",
        )
        return any(marker in joined for marker in markers)

    @staticmethod
    def draw_debug_overlay(
        frame: np.ndarray,
        matches: Sequence[MatchResult],
        ocr_tokens: Sequence[OCRToken] = (),
        planned_target: Optional[MatchResult] = None,
        status_text: str = "",
    ) -> np.ndarray:
        """Render bounding boxes, confidence scores, OCR tags, and planned target onto a copy."""
        canvas = frame.copy()
        color_map = {
            "restore_button": (0, 200, 0),
            "select_all_checkbox": (255, 160, 0),
            "row_checkbox": (255, 220, 0),
            "confirm_restore_button": (0, 220, 220),
            "conflict_keep_both": (0, 165, 255),
            "conflict_replace": (0, 140, 255),
            "conflict_skip": (0, 140, 255),
            "restoring_toast": (200, 180, 0),
            "empty_bin_indicator": (180, 180, 180),
        }

        for m in matches:
            color = color_map.get(m.label, (200, 200, 255))
            cv2.rectangle(canvas, (m.box.left, m.box.top), (m.box.right, m.box.bottom), color, 2)
            tag = f"{m.label}:{m.confidence:.2f}"
            cv2.putText(
                canvas,
                tag,
                (m.box.left, max(16, m.box.top - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                color,
                1,
                cv2.LINE_AA,
            )

        for tok in ocr_tokens:
            cv2.rectangle(canvas, (tok.box.left, tok.box.top), (tok.box.right, tok.box.bottom), (120, 120, 120), 1)

        if planned_target is not None:
            cx, cy = planned_target.box.center
            cv2.rectangle(
                canvas,
                (planned_target.box.left - 3, planned_target.box.top - 3),
                (planned_target.box.right + 3, planned_target.box.bottom + 3),
                (255, 0, 255),
                2,
            )
            cv2.drawMarker(canvas, (cx, cy), (255, 0, 255), cv2.MARKER_CROSS, 16, 2)

        if status_text:
            cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 28), (20, 20, 20), -1)
            cv2.putText(
                canvas,
                status_text,
                (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
        return canvas
