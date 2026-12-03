"""Unit tests for the OneDrive Recycle Bin restoration FSM."""

from __future__ import annotations

from pathlib import Path
import cv2
import numpy as np

from controller import HotkeyState, SafeInputController, WindowManager
from models import AppConfig, OCRToken, Rect, WindowInfo
from state_machine import FSMState, OneDriveRestoreFSM
from vision import TemplateStore, VisionEngine


def _checkbox_img() -> np.ndarray:
    img = np.full((18, 18, 3), 240, dtype=np.uint8)
    cv2.circle(img, (9, 9), 6, (90, 90, 90), 2)
    cv2.circle(img, (9, 9), 2, (200, 100, 30), -1)
    return img


def _button_img(label: str, color: tuple[int, int, int] = (210, 120, 20)) -> np.ndarray:
    img = np.full((30, 100, 3), color, dtype=np.uint8)
    cv2.rectangle(img, (1, 1), (98, 28), (255, 255, 255), 1)
    cv2.putText(img, label, (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    return img


class FakeWindowManager(WindowManager):
    def __init__(self) -> None:
        super().__init__(["OneDrive"], ["Edge"])

    def list_windows(self) -> list[WindowInfo]:
        return [
            WindowInfo(
                hwnd=1,
                title="Recycle bin - OneDrive - Microsoft Edge",
                rect=Rect(0, 0, 800, 600),
                is_foreground=True,
            )
        ]


class FakeBackend:
    def __init__(self) -> None:
        self.clicks: list[tuple[int, int, bool]] = []
        self.moves: list[tuple[int, int]] = []
        self.scrolls: int = 0
        self.refreshes: int = 0

    def get_cursor_pos(self) -> tuple[int, int]:
        return (400, 400)

    def move_to(self, x: int, y: int) -> None:
        self.moves.append((x, y))

    def click(self, x: int, y: int, shift: bool = False) -> None:
        self.clicks.append((x, y, shift))

    def scroll(self, amount: int) -> None:
        self.scrolls += 1

    def press_f5(self) -> None:
        self.refreshes += 1


class ScriptedCapturer:
    def __init__(self, frames: list[np.ndarray]) -> None:
        self._frames = frames
        self._idx = 0

    def grab(self, _region: Rect) -> np.ndarray:
        frame = self._frames[min(self._idx, len(self._frames) - 1)]
        self._idx += 1
        return frame


def _build_templates(tmp_path: Path) -> TemplateStore:
    store = TemplateStore(tmp_path / "templates", tmp_path / "templates" / "calibration.json")
    store.save_template("row_checkbox", _checkbox_img())
    store.save_template("restore_button", _button_img("Restore"))
    store.save_template("confirm_restore_button", _button_img("Yes", (0, 150, 40)))
    store.save_template("conflict_keep_both", _button_img("Keep both", (40, 130, 200)))
    store.save_template("empty_bin_indicator", _button_img("Empty", (130, 130, 130)))
    store.save_calibration(Rect(0, 80, 800, 520))
    return store


def test_fsm_happy_path_restore_confirm_and_empty_exit(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.window.viewport_roi = Rect(0, 80, 800, 520)
    cfg.paths.logs_dir = str(tmp_path / "logs")
    cfg.vision.scales = [1.0]
    cfg.strategy.refresh_after_batch = False
    cfg.strategy.empty_confirm_refreshes = 0
    cfg.timing.dialog_wait_timeout_s = 0.2
    cfg.timing.completion_timeout_s = 1.0

    templates = _build_templates(tmp_path)
    cb = templates.get("row_checkbox")
    restore = templates.get("restore_button")
    confirm = templates.get("confirm_restore_button")
    empty = templates.get("empty_bin_indicator")
    assert cb is not None and restore is not None and confirm is not None and empty is not None

    # Frame 0: non-empty check; Frame 1: rows visible (2 checkboxes); Frame 2: Restore visible after select
    # Frame 3: Confirm dialog; Frame 4: Clean shifted list (no dialog); Frame 5: Completion changed frame
    # Frame 6: Empty bin indicator -> DONE
    f_list = np.full((520, 800, 3), 245, dtype=np.uint8)
    f_list[120:138, 40:58] = cb
    f_list[170:188, 40:58] = cb

    f_selected = f_list.copy()
    f_selected[20:50, 120:220] = restore

    f_confirm = f_selected.copy()
    f_confirm[240:270, 340:440] = confirm

    f_restored = np.full((520, 800, 3), 230, dtype=np.uint8)
    f_empty = np.full((520, 800, 3), 245, dtype=np.uint8)
    f_empty[220:250, 320:420] = empty

    capturer = ScriptedCapturer([f_list, f_list, f_selected, f_confirm, f_restored, f_restored, f_empty])

    def fake_ocr(img: np.ndarray) -> list[OCRToken]:
        # When inspecting cropped Restore button region (small crop), return "Restore"
        if img.shape[0] < 100 and img.shape[1] < 200:
            return [OCRToken("Restore", Rect(2, 2, 60, 20), 0.99)]
        return []

    clock = [0.0]

    def fake_sleep(dt: float) -> None:
        clock[0] += dt

    def fake_mono() -> float:
        clock[0] += 0.05
        return clock[0]

    backend = FakeBackend()
    hotkeys = HotkeyState()
    win_mgr = FakeWindowManager()
    ctrl = SafeInputController(cfg, win_mgr, hotkeys, backend=backend, dry_run=False)
    vision = VisionEngine(cfg.vision, ocr_backend=fake_ocr)

    fsm = OneDriveRestoreFSM(
        config=cfg,
        capturer=capturer,
        vision=vision,
        templates=templates,
        window_manager=win_mgr,
        controller=ctrl,
        hotkey_state=hotkeys,
        sleep_fn=fake_sleep,
        monotonic_fn=fake_mono,
    )

    telemetry = fsm.run(max_steps=30)
    assert fsm.state == FSMState.DONE
    assert telemetry.batches_completed == 1
    assert telemetry.estimated_items_restored == 2
    assert telemetry.confirmations_handled == 1
    assert len(backend.clicks) >= 4  # 2 checkboxes + restore + confirm


def test_fsm_handles_conflict_modal_and_scroll_refresh_cooldown(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.window.viewport_roi = Rect(0, 80, 800, 520)
    cfg.paths.logs_dir = str(tmp_path / "logs")
    cfg.vision.scales = [1.0]
    cfg.safety.max_stalls_before_refresh = 2
    cfg.safety.refresh_cooldown_seconds = 10.0
    cfg.strategy.refresh_after_batch = False
    cfg.strategy.empty_confirm_refreshes = 0
    cfg.timing.dialog_wait_timeout_s = 0.2
    cfg.timing.completion_timeout_s = 0.5
    cfg.strategy.hover_sweep_enabled = False

    templates = _build_templates(tmp_path)
    conflict = templates.get("conflict_keep_both")
    empty = templates.get("empty_bin_indicator")
    assert conflict is not None and empty is not None

    # Force 2 stalls -> scroll then F5 refresh -> then empty bin
    f_blank = np.full((520, 800, 3), 245, dtype=np.uint8)
    f_empty = np.full((520, 800, 3), 245, dtype=np.uint8)
    f_empty[220:250, 320:420] = empty

    capturer = ScriptedCapturer([f_blank, f_blank, f_blank, f_blank, f_empty])
    clock = [0.0]

    def fake_sleep(dt: float) -> None:
        clock[0] += dt

    def fake_mono() -> float:
        clock[0] += 0.1
        return clock[0]

    backend = FakeBackend()
    hotkeys = HotkeyState()
    win_mgr = FakeWindowManager()
    ctrl = SafeInputController(cfg, win_mgr, hotkeys, backend=backend, dry_run=False)
    vision = VisionEngine(cfg.vision, ocr_backend=lambda _i: [])

    fsm = OneDriveRestoreFSM(
        config=cfg,
        capturer=capturer,
        vision=vision,
        templates=templates,
        window_manager=win_mgr,
        controller=ctrl,
        hotkey_state=hotkeys,
        sleep_fn=fake_sleep,
        monotonic_fn=fake_mono,
    )

    telemetry = fsm.run(max_steps=30)
    assert fsm.state == FSMState.DONE
    assert backend.scrolls == 1
    assert backend.refreshes == 1
    assert telemetry.refreshes == 1


def test_fsm_emergency_stop_aborts_immediately(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.paths.logs_dir = str(tmp_path / "logs")
    templates = _build_templates(tmp_path)
    hotkeys = HotkeyState()
    hotkeys.request_stop()

    win_mgr = FakeWindowManager()
    ctrl = SafeInputController(cfg, win_mgr, hotkeys, backend=FakeBackend(), dry_run=False)
    fsm = OneDriveRestoreFSM(
        config=cfg,
        capturer=ScriptedCapturer([np.zeros((100, 100, 3), dtype=np.uint8)]),
        vision=VisionEngine(cfg.vision),
        templates=templates,
        window_manager=win_mgr,
        controller=ctrl,
        hotkey_state=hotkeys,
    )
    telemetry = fsm.run()
    assert fsm.state == FSMState.ABORTED
    assert "emergency stop" in telemetry.stop_reason.lower()


def test_fsm_handles_conflict_modal_and_blocks_destructive_click(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.window.viewport_roi = Rect(0, 80, 800, 520)
    cfg.paths.logs_dir = str(tmp_path / "logs")
    cfg.vision.scales = [1.0]
    cfg.strategy.refresh_after_batch = False
    cfg.strategy.empty_confirm_refreshes = 0
    cfg.timing.dialog_wait_timeout_s = 0.25
    cfg.timing.completion_timeout_s = 0.8

    templates = _build_templates(tmp_path)
    cb = templates.get("row_checkbox")
    restore = templates.get("restore_button")
    conflict = templates.get("conflict_keep_both")
    empty = templates.get("empty_bin_indicator")
    assert cb is not None and restore is not None and conflict is not None and empty is not None

    f_list = np.full((520, 800, 3), 245, dtype=np.uint8)
    f_list[120:138, 40:58] = cb
    f_selected = f_list.copy()
    f_selected[20:50, 120:220] = restore
    f_conflict = f_selected.copy()
    f_conflict[240:270, 340:440] = conflict
    f_restored = np.full((520, 800, 3), 220, dtype=np.uint8)
    f_empty = np.full((520, 800, 3), 245, dtype=np.uint8)
    f_empty[220:250, 320:420] = empty

    # Conflict test
    capturer = ScriptedCapturer([f_list, f_list, f_selected, f_conflict, f_restored, f_restored, f_empty])
    clock = [0.0]

    def fake_sleep(dt: float) -> None:
        clock[0] += dt

    def fake_mono() -> float:
        clock[0] += 0.05
        return clock[0]

    backend = FakeBackend()
    hotkeys = HotkeyState()
    win_mgr = FakeWindowManager()
    ctrl = SafeInputController(cfg, win_mgr, hotkeys, backend=backend, dry_run=False)
    vision = VisionEngine(cfg.vision, ocr_backend=lambda img: [OCRToken("Restore", Rect(2, 2, 50, 20), 0.98)] if img.shape[0] < 100 else [])

    fsm = OneDriveRestoreFSM(
        config=cfg,
        capturer=capturer,
        vision=vision,
        templates=templates,
        window_manager=win_mgr,
        controller=ctrl,
        hotkey_state=hotkeys,
        sleep_fn=fake_sleep,
        monotonic_fn=fake_mono,
    )
    telemetry = fsm.run(max_steps=30)
    assert fsm.state == FSMState.DONE
    assert telemetry.conflicts_handled == 1
    assert telemetry.batches_completed == 1

    # Destructive click block test: OCR reports "Empty recycle bin" -> must abort after max_consecutive_errors with 0 Restore clicks
    cfg_block = AppConfig()
    cfg_block.window.viewport_roi = Rect(0, 80, 800, 520)
    cfg_block.paths.logs_dir = str(tmp_path / "logs_blocked")
    cfg_block.vision.scales = [1.0]
    cfg_block.safety.max_consecutive_errors = 1

    backend_block = FakeBackend()
    ctrl_block = SafeInputController(cfg_block, win_mgr, HotkeyState(), backend=backend_block, dry_run=False)
    vision_block = VisionEngine(
        cfg_block.vision,
        ocr_backend=lambda img: [OCRToken("Empty recycle bin", Rect(2, 2, 80, 20), 0.99)] if img.shape[0] < 100 else [],
    )
    fsm_block = OneDriveRestoreFSM(
        config=cfg_block,
        capturer=ScriptedCapturer([f_list, f_list, f_selected]),
        vision=vision_block,
        templates=templates,
        window_manager=win_mgr,
        controller=ctrl_block,
        hotkey_state=ctrl_block.hotkey_state,
        sleep_fn=fake_sleep,
        monotonic_fn=fake_mono,
    )
    tel_block = fsm_block.run(max_steps=15)
    assert fsm_block.state == FSMState.ABORTED
    assert tel_block.errors == 1
    assert len(backend_block.clicks) == 1  # only the 1 checkbox; Restore click was blocked!
    assert any(Path(cfg_block.paths.logs_dir).glob("blocked_click_*.png"))


def test_fsm_dry_run_completes_without_real_clicks(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.window.viewport_roi = Rect(0, 80, 800, 520)
    cfg.paths.logs_dir = str(tmp_path / "logs_dry")
    cfg.vision.scales = [1.0]

    templates = _build_templates(tmp_path)
    cb = templates.get("row_checkbox")
    restore = templates.get("restore_button")
    assert cb is not None and restore is not None

    f_list = np.full((520, 800, 3), 245, dtype=np.uint8)
    f_list[120:138, 40:58] = cb
    f_selected = f_list.copy()
    f_selected[20:50, 120:220] = restore

    backend = FakeBackend()
    hotkeys = HotkeyState()
    win_mgr = FakeWindowManager()
    ctrl = SafeInputController(cfg, win_mgr, hotkeys, backend=backend, dry_run=True)
    vision = VisionEngine(cfg.vision, ocr_backend=lambda img: [OCRToken("Restore", Rect(2, 2, 50, 20), 0.99)] if img.shape[0] < 100 else [])

    fsm = OneDriveRestoreFSM(
        config=cfg,
        capturer=ScriptedCapturer([f_list, f_list, f_selected]),
        vision=vision,
        templates=templates,
        window_manager=win_mgr,
        controller=ctrl,
        hotkey_state=hotkeys,
        sleep_fn=lambda _t: None,
    )
    telemetry = fsm.run(max_steps=15)
    assert fsm.state == FSMState.DONE
    assert telemetry.batches_completed == 1
    assert backend.clicks == []


def test_fsm_select_all_falls_back_to_name_header_hover_click(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.window.viewport_roi = Rect(0, 80, 800, 520)
    cfg.paths.logs_dir = str(tmp_path / "logs_hdr")
    cfg.vision.scales = [1.0]
    cfg.strategy.mode = "select_all"
    cfg.strategy.refresh_after_batch = False
    cfg.strategy.empty_confirm_refreshes = 0
    cfg.timing.dialog_wait_timeout_s = 0.2
    cfg.timing.completion_timeout_s = 0.8

    templates = _build_templates(tmp_path)
    name_hdr = np.full((26, 76, 3), 30, dtype=np.uint8)
    cv2.putText(name_hdr, "Name", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 2)
    templates.save_template("name_header", name_hdr)
    restore = templates.get("restore_button")
    empty = templates.get("empty_bin_indicator")
    assert restore is not None and empty is not None

    # Frame with Name header visible, NO select_all_checkbox visible yet (hover-hidden circle)
    f_unselected = np.full((520, 800, 3), 245, dtype=np.uint8)
    f_unselected[120:146, 120:196] = name_hdr

    f_selected = f_unselected.copy()
    f_selected[20:50, 120:220] = restore

    f_restored = np.full((520, 800, 3), 200, dtype=np.uint8)
    f_empty = np.full((520, 800, 3), 245, dtype=np.uint8)
    f_empty[220:250, 320:420] = empty

    capturer = ScriptedCapturer([f_unselected, f_unselected, f_selected, f_restored, f_restored, f_empty])
    clock = [0.0]

    def fake_sleep(dt: float) -> None:
        clock[0] += dt

    def fake_mono() -> float:
        clock[0] += 0.05
        return clock[0]

    backend = FakeBackend()
    hotkeys = HotkeyState()
    win_mgr = FakeWindowManager()
    ctrl = SafeInputController(cfg, win_mgr, hotkeys, backend=backend, dry_run=False)
    vision = VisionEngine(cfg.vision, ocr_backend=lambda img: [OCRToken("Restore", Rect(2, 2, 50, 20), 0.99)] if img.shape[0] < 100 else [])

    fsm = OneDriveRestoreFSM(
        config=cfg,
        capturer=capturer,
        vision=vision,
        templates=templates,
        window_manager=win_mgr,
        controller=ctrl,
        hotkey_state=hotkeys,
        sleep_fn=fake_sleep,
        monotonic_fn=fake_mono,
    )
    telemetry = fsm.run(max_steps=25)
    assert fsm.state == FSMState.DONE
    assert telemetry.batches_completed == 1
    assert any("select_all_from_name_header" in entry for entry in ctrl.action_log)


def test_fsm_dry_run_unselected_exits_cleanly_without_looping(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.window.viewport_roi = Rect(0, 80, 800, 520)
    cfg.paths.logs_dir = str(tmp_path / "logs_dry_unsel")
    cfg.vision.scales = [1.0]
    cfg.strategy.mode = "select_all"
    cfg.strategy.empty_confirm_refreshes = 0

    templates = _build_templates(tmp_path)
    name_hdr = np.full((26, 76, 3), 30, dtype=np.uint8)
    cv2.putText(name_hdr, "Name", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 2)
    templates.save_template("name_header", name_hdr)

    f_unselected = np.full((520, 800, 3), 245, dtype=np.uint8)
    f_unselected[120:146, 120:196] = name_hdr

    backend = FakeBackend()
    hotkeys = HotkeyState()
    win_mgr = FakeWindowManager()
    ctrl = SafeInputController(cfg, win_mgr, hotkeys, backend=backend, dry_run=True)

    fsm = OneDriveRestoreFSM(
        config=cfg,
        capturer=ScriptedCapturer([f_unselected]),
        vision=VisionEngine(cfg.vision, ocr_backend=lambda _i: []),
        templates=templates,
        window_manager=win_mgr,
        controller=ctrl,
        hotkey_state=hotkeys,
        sleep_fn=lambda _t: None,
    )
    telemetry = fsm.run(max_steps=10)
    assert fsm.state == FSMState.DONE
    assert backend.clicks == []
    assert any("select_all_from_name_header" in entry for entry in ctrl.action_log)
    assert "select 1 item in edge" in telemetry.stop_reason.lower()


def test_fsm_refreshes_after_batch_and_confirms_empty_before_done(tmp_path: Path) -> None:
    cfg = AppConfig()
    cfg.window.viewport_roi = Rect(0, 80, 800, 520)
    cfg.paths.logs_dir = str(tmp_path / "logs_refresh_loop")
    cfg.vision.scales = [1.0]
    cfg.strategy.mode = "select_all"
    cfg.strategy.refresh_after_batch = True
    cfg.strategy.empty_confirm_refreshes = 1
    cfg.timing.dialog_wait_timeout_s = 0.2
    cfg.timing.completion_timeout_s = 0.8
    cfg.timing.after_refresh_wait_s = 0.1
    cfg.timing.page_load_timeout_s = 0.5

    templates = _build_templates(tmp_path)
    name_hdr = np.full((26, 76, 3), 30, dtype=np.uint8)
    cv2.putText(name_hdr, "Name", (6, 19), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 2)
    templates.save_template("name_header", name_hdr)
    restore = templates.get("restore_button")
    empty = templates.get("empty_bin_indicator")
    assert restore is not None and empty is not None

    f_unselected = np.full((520, 800, 3), 245, dtype=np.uint8)
    f_unselected[120:146, 120:196] = name_hdr

    f_selected = f_unselected.copy()
    f_selected[20:50, 120:220] = restore

    f_restored = np.full((520, 800, 3), 200, dtype=np.uint8)
    f_empty = np.full((520, 800, 3), 245, dtype=np.uint8)
    f_empty[220:250, 320:420] = empty

    # Batch 1 -> refresh -> transient empty -> confirm refresh loads Batch 2 -> refresh -> truly empty -> DONE
    frames = [
        f_unselected,   # B1 CHECK_EMPTY
        f_unselected,   # B1 SELECT_ITEMS
        f_selected,     # B1 CLICK_RESTORE
        f_restored,     # B1 HANDLE_DIALOGS
        f_restored,     # B1 WAIT_FOR_COMPLETION
        f_empty,        # B1 post-restore reload poll -> transient empty!
        f_empty,        # CHECK_EMPTY sees empty -> triggers confirm refresh #1
        f_unselected,   # Confirm refresh reload poll -> Batch 2 loaded!
        f_unselected,   # B2 CHECK_EMPTY
        f_unselected,   # B2 SELECT_ITEMS
        f_selected,     # B2 CLICK_RESTORE
        f_restored,     # B2 HANDLE_DIALOGS
        f_restored,     # B2 WAIT_FOR_COMPLETION
        f_empty,        # B2 post-restore reload poll
        f_empty,        # CHECK_EMPTY #1 -> triggers confirm refresh #1
        f_empty,        # Confirm refresh reload poll -> still empty
        f_empty,        # CHECK_EMPTY #2 -> DONE!
    ]
    capturer = ScriptedCapturer(frames)
    clock = [0.0]

    def fake_sleep(dt: float) -> None:
        clock[0] += dt

    def fake_mono() -> float:
        clock[0] += 0.05
        return clock[0]

    backend = FakeBackend()
    hotkeys = HotkeyState()
    win_mgr = FakeWindowManager()
    ctrl = SafeInputController(cfg, win_mgr, hotkeys, backend=backend, dry_run=False)
    vision = VisionEngine(
        cfg.vision,
        ocr_backend=lambda img: [OCRToken("Restore", Rect(2, 2, 50, 20), 0.99)] if img.shape[0] < 100 else [],
    )

    fsm = OneDriveRestoreFSM(
        config=cfg,
        capturer=capturer,
        vision=vision,
        templates=templates,
        window_manager=win_mgr,
        controller=ctrl,
        hotkey_state=hotkeys,
        sleep_fn=fake_sleep,
        monotonic_fn=fake_mono,
    )
    telemetry = fsm.run(max_steps=40)
    assert fsm.state == FSMState.DONE
    assert telemetry.batches_completed == 2
    # 2 batch refreshes + 1 transient empty confirm refresh + 1 final empty confirm refresh = 4
    assert telemetry.refreshes == 4
    assert backend.refreshes == 4


