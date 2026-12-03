"""Core typed data models and configuration loader for OneDrive Recycle Bin CV automation."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional
import time
import yaml


@dataclass(frozen=True)
class Rect:
    """Axis-aligned screen or viewport rectangle in pixels."""

    left: int
    top: int
    width: int
    height: int

    def __post_init__(self) -> None:
        if self.width < 0 or self.height < 0:
            raise ValueError(f"Rect dimensions must be non-negative, got {self.width}x{self.height}")

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> tuple[int, int]:
        return (self.left + self.width // 2, self.top + self.height // 2)

    def contains(self, x: int, y: int, margin: int = 0) -> bool:
        """Return True if (x, y) lies strictly inside this rectangle with optional margin."""
        return (
            self.left + margin <= x <= self.right - margin
            and self.top + margin <= y <= self.bottom - margin
        )

    def clamp_point(self, x: int, y: int, margin: int = 0) -> tuple[int, int]:
        """Clamp (x, y) inside this rectangle respecting margin."""
        min_x = self.left + margin
        max_x = max(min_x, self.right - margin)
        min_y = self.top + margin
        max_y = max(min_y, self.bottom - margin)
        return (min(max(x, min_x), max_x), min(max(y, min_y), max_y))

    def intersect(self, other: Rect) -> Optional[Rect]:
        """Return intersection rectangle, or None if disjoint."""
        left = max(self.left, other.left)
        top = max(self.top, other.top)
        right = min(self.right, other.right)
        bottom = min(self.bottom, other.bottom)
        if right <= left or bottom <= top:
            return None
        return Rect(left=left, top=top, width=right - left, height=bottom - top)

    def expand(self, pad_x: int, pad_y: int, bounds: Optional[Rect] = None) -> Rect:
        """Expand rectangle outward by (pad_x, pad_y), optionally clamped to bounds."""
        rect = Rect(
            left=self.left - pad_x,
            top=self.top - pad_y,
            width=self.width + 2 * pad_x,
            height=self.height + 2 * pad_y,
        )
        if bounds is not None:
            clipped = rect.intersect(bounds)
            return clipped if clipped is not None else Rect(bounds.left, bounds.top, 0, 0)
        return rect

    def iou(self, other: Rect) -> float:
        """Compute Intersection-over-Union with another rectangle."""
        inter = self.intersect(other)
        if inter is None or inter.area == 0:
            return 0.0
        union = self.area + other.area - inter.area
        return inter.area / union if union > 0 else 0.0

    def offset_by(self, dx: int, dy: int) -> Rect:
        """Return a translated copy of this rectangle."""
        return Rect(self.left + dx, self.top + dy, self.width, self.height)

    def to_mss_monitor(self) -> dict[str, int]:
        """Convert to mss capture monitor dictionary."""
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }

    def to_dict(self) -> dict[str, int]:
        return {
            "left": self.left,
            "top": self.top,
            "width": self.width,
            "height": self.height,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Rect:
        return cls(
            left=int(data["left"]),
            top=int(data["top"]),
            width=int(data["width"]),
            height=int(data["height"]),
        )


@dataclass(frozen=True)
class MatchResult:
    """Result of a template match inside a captured frame."""

    label: str
    box: Rect
    confidence: float
    scale: float = 1.0
    ocr_text: str = ""


@dataclass(frozen=True)
class OCRToken:
    """Detected text region from OCR."""

    text: str
    box: Rect
    confidence: float


@dataclass(frozen=True)
class WindowInfo:
    """Snapshot of a desktop browser window."""

    hwnd: int
    title: str
    rect: Rect
    is_foreground: bool
    process_name: str = ""


@dataclass
class WindowConfig:
    title_keywords: list[str] = field(default_factory=lambda: ["OneDrive", "Recycle bin"])
    browser_keywords: list[str] = field(default_factory=lambda: ["Edge"])
    viewport_roi: Optional[Rect] = None
    require_foreground: bool = True


@dataclass
class VisionConfig:
    match_threshold: float = 0.82
    checkbox_threshold: float = 0.78
    dialog_threshold: float = 0.80
    scales: list[float] = field(default_factory=lambda: [0.85, 0.92, 1.0, 1.08, 1.15])
    nms_iou_threshold: float = 0.35
    use_grayscale: bool = True
    ocr_engine: str = "rapidocr"
    ocr_min_confidence: float = 0.60


@dataclass
class StrategyConfig:
    mode: str = "row_batch"
    max_batch_size: int = 25
    use_shift_click_range: bool = False
    hover_sweep_enabled: bool = True
    hover_sweep_x_ratio: float = 0.045
    hover_sweep_steps: int = 14
    conflict_action: str = "keep_both"
    allow_restore_all: bool = False
    refresh_after_batch: bool = True
    empty_confirm_refreshes: int = 2


@dataclass
class SafetyConfig:
    forbidden_button_labels: list[str] = field(
        default_factory=lambda: ["delete", "empty recycle bin", "empty", "permanently"]
    )
    required_restore_labels: list[str] = field(default_factory=lambda: ["restore"])
    max_consecutive_errors: int = 5
    max_stalls_before_refresh: int = 3
    refresh_cooldown_seconds: float = 15.0
    roi_edge_margin_px: int = 4


@dataclass
class TimingConfig:
    action_delay_min_s: float = 0.12
    action_delay_max_s: float = 0.28
    after_select_wait_s: float = 0.45
    after_restore_click_wait_s: float = 0.80
    dialog_poll_interval_s: float = 0.50
    dialog_wait_timeout_s: float = 4.0
    completion_poll_interval_s: float = 0.75
    completion_timeout_s: float = 45.0
    scroll_wait_s: float = 1.0
    scroll_amount: int = -450
    after_refresh_wait_s: float = 2.5
    page_load_timeout_s: float = 12.0
    backoff_base_s: float = 2.0
    backoff_max_s: float = 30.0


@dataclass
class HotkeyConfig:
    pause_resume: str = "f9"
    emergency_stop: str = "f12"


@dataclass
class PathsConfig:
    templates_dir: str = "templates"
    logs_dir: str = "logs"
    calibration_file: str = "templates/calibration.json"


@dataclass
class AppConfig:
    window: WindowConfig = field(default_factory=WindowConfig)
    vision: VisionConfig = field(default_factory=VisionConfig)
    strategy: StrategyConfig = field(default_factory=StrategyConfig)
    safety: SafetyConfig = field(default_factory=SafetyConfig)
    timing: TimingConfig = field(default_factory=TimingConfig)
    hotkeys: HotkeyConfig = field(default_factory=HotkeyConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)


@dataclass
class RunTelemetry:
    """Live telemetry counters for the automation session."""

    batches_completed: int = 0
    estimated_items_restored: int = 0
    conflicts_handled: int = 0
    confirmations_handled: int = 0
    retries: int = 0
    refreshes: int = 0
    errors: int = 0
    start_time: float = field(default_factory=time.monotonic)
    last_state: str = "INIT"
    last_action: str = "Starting"
    stop_reason: str = ""

    @property
    def elapsed_seconds(self) -> float:
        return max(0.0, time.monotonic() - self.start_time)


def load_config(path: str | Path = "config.yaml") -> AppConfig:
    """Load YAML configuration into typed dataclasses with validation."""
    cfg_path = Path(path)
    raw: dict[str, Any] = {}
    if cfg_path.exists():
        with cfg_path.open("r", encoding="utf-8") as handle:
            loaded = yaml.safe_load(handle)
            if isinstance(loaded, dict):
                raw = loaded

    win_raw = dict(raw.get("window") or {})
    roi_raw = win_raw.pop("viewport_roi", None)
    viewport_roi = Rect.from_dict(roi_raw) if isinstance(roi_raw, dict) else None
    window_cfg = WindowConfig(viewport_roi=viewport_roi, **win_raw)

    vision_cfg = VisionConfig(**(raw.get("vision") or {}))
    strategy_cfg = StrategyConfig(**(raw.get("strategy") or {}))
    if strategy_cfg.mode not in {"row_batch", "select_all"}:
        raise ValueError(f"Unsupported strategy.mode: {strategy_cfg.mode!r}")
    if strategy_cfg.conflict_action not in {"keep_both", "replace", "skip"}:
        raise ValueError(f"Unsupported strategy.conflict_action: {strategy_cfg.conflict_action!r}")

    safety_cfg = SafetyConfig(**(raw.get("safety") or {}))
    timing_cfg = TimingConfig(**(raw.get("timing") or {}))
    hotkey_cfg = HotkeyConfig(**(raw.get("hotkeys") or {}))
    paths_cfg = PathsConfig(**(raw.get("paths") or {}))

    return AppConfig(
        window=window_cfg,
        vision=vision_cfg,
        strategy=strategy_cfg,
        safety=safety_cfg,
        timing=timing_cfg,
        hotkeys=hotkey_cfg,
        paths=paths_cfg,
    )
