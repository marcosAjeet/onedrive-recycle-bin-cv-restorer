"""Unit tests for Edge window locking, ROI clamping, corner failsafe, and dry-run controller."""

from __future__ import annotations

import pytest

from controller import (
    EmergencyStopError,
    HotkeyState,
    SafeInputController,
    SafetyViolationError,
    WindowManager,
)
from models import AppConfig, Rect, WindowInfo


class FakeWindowManager(WindowManager):
    def __init__(self, windows: list[WindowInfo]) -> None:
        super().__init__(["OneDrive", "Recycle bin"], ["Edge"])
        self._windows = windows

    def list_windows(self) -> list[WindowInfo]:
        return list(self._windows)


class FakeBackend:
    def __init__(self, cursor: tuple[int, int] = (500, 500)) -> None:
        self.cursor = cursor
        self.clicks: list[tuple[int, int, bool]] = []
        self.moves: list[tuple[int, int]] = []
        self.scrolls: list[int] = []
        self.refreshes: int = 0

    def get_cursor_pos(self) -> tuple[int, int]:
        return self.cursor

    def move_to(self, x: int, y: int) -> None:
        self.moves.append((x, y))
        self.cursor = (x, y)

    def click(self, x: int, y: int, shift: bool = False) -> None:
        self.clicks.append((x, y, shift))

    def scroll(self, amount: int) -> None:
        self.scrolls.append(amount)

    def press_f5(self) -> None:
        self.refreshes += 1


def _edge_win(is_fg: bool = True) -> WindowInfo:
    return WindowInfo(
        hwnd=101,
        title="Recycle bin - OneDrive - Personal - Microsoft Edge",
        rect=Rect(100, 50, 1200, 800),
        is_foreground=is_fg,
    )


def test_window_manager_computes_and_intersects_roi() -> None:
    mgr = FakeWindowManager([_edge_win(True)])
    win = mgr.find_edge_onedrive_window()
    assert win is not None
    assert "OneDrive" in win.title

    # Calibrated ROI extending slightly beyond window should clamp to intersection
    oversized = Rect(50, 100, 1400, 900)
    eff = mgr.compute_effective_roi(win.rect, oversized)
    assert eff == Rect(100, 100, 1200, 750)


def test_window_manager_matches_msedge_process_without_edge_in_title() -> None:
    win = WindowInfo(
        hwnd=202,
        title="Recycle Bin - OneDrive",
        rect=Rect(0, 0, 1920, 1080),
        is_foreground=False,
        process_name="msedge.exe",
    )
    mgr = FakeWindowManager([win])
    found = mgr.find_edge_onedrive_window()
    assert found is not None
    assert found.hwnd == 202


def test_controller_blocks_out_of_roi_and_background_focus() -> None:
    cfg = AppConfig()
    cfg.safety.roi_edge_margin_px = 5
    roi = Rect(100, 150, 800, 600)

    # Foreground Edge allows clicks strictly inside ROI
    mgr_fg = FakeWindowManager([_edge_win(True)])
    backend = FakeBackend()
    ctrl = SafeInputController(cfg, mgr_fg, HotkeyState(), backend=backend, dry_run=False)

    sx, sy = ctrl.click_box(Rect(40, 40, 60, 24), roi, "restore_button")
    assert roi.contains(sx, sy, margin=5)
    assert len(backend.clicks) == 1

    # Box outside ROI must raise SafetyViolationError
    with pytest.raises(SafetyViolationError):
        ctrl.click_box(Rect(850, 40, 40, 20), roi, "outside")

    # Background Edge window must raise SafetyViolationError when require_foreground=True
    mgr_bg = FakeWindowManager([_edge_win(False)])
    ctrl_bg = SafeInputController(cfg, mgr_bg, HotkeyState(), backend=backend, dry_run=False)
    with pytest.raises(SafetyViolationError):
        ctrl_bg.click_box(Rect(40, 40, 60, 24), roi, "restore_button")


def test_controller_failsafe_and_dry_run() -> None:
    cfg = AppConfig()
    roi = Rect(100, 150, 800, 600)
    mgr = FakeWindowManager([_edge_win(True)])
    backend = FakeBackend(cursor=(0, 1))
    hotkeys = HotkeyState()

    # Corner failsafe triggers EmergencyStopError when not dry_run
    ctrl = SafeInputController(cfg, mgr, hotkeys, backend=backend, dry_run=False)
    with pytest.raises(EmergencyStopError):
        ctrl.click_box(Rect(40, 40, 60, 24), roi, "restore_button")
    assert hotkeys.stop_requested

    # Dry-run never invokes real backend clicks even when F12 not set
    hotkeys_dry = HotkeyState()
    backend_dry = FakeBackend(cursor=(400, 400))
    ctrl_dry = SafeInputController(cfg, mgr, hotkeys_dry, backend=backend_dry, dry_run=True)
    ctrl_dry.click_box(Rect(40, 40, 60, 24), roi, "restore_button")
    ctrl_dry.scroll_inside_roi(roi)
    ctrl_dry.press_refresh()
    assert backend_dry.clicks == []
    assert backend_dry.scrolls == []
    assert backend_dry.refreshes == 0
    assert len(ctrl_dry.action_log) == 3
