"""Finite State Machine orchestrating OneDrive Personal Recycle Bin restoration."""

from __future__ import annotations

from datetime import datetime
from enum import Enum
import logging
from pathlib import Path
import time
from typing import Callable, Optional, Protocol
import cv2
import numpy as np

from controller import (
    EmergencyStopError,
    HotkeyState,
    SafeInputController,
    SafetyViolationError,
    WindowManager,
)
from models import AppConfig, MatchResult, OCRToken, Rect, RunTelemetry
from vision import TemplateStore, VisionEngine

logger = logging.getLogger(__name__)


class FrameCapturer(Protocol):
    def grab(self, region: Rect) -> np.ndarray: ...


class FSMState(str, Enum):
    CHECK_EDGE_WINDOW = "CHECK_EDGE_WINDOW"
    CHECK_EMPTY = "CHECK_EMPTY"
    SELECT_ITEMS = "SELECT_ITEMS"
    CLICK_RESTORE = "CLICK_RESTORE"
    HANDLE_DIALOGS = "HANDLE_DIALOGS"
    WAIT_FOR_COMPLETION = "WAIT_FOR_COMPLETION"
    SCROLL_OR_REFRESH = "SCROLL_OR_REFRESH"
    DONE = "DONE"
    ABORTED = "ABORTED"


FrameObserver = Callable[[np.ndarray, list[MatchResult], list[OCRToken], Optional[MatchResult], str], None]


class OneDriveRestoreFSM:
    """Resilient 7-state FSM for automating OneDrive Personal Recycle Bin restores."""

    def __init__(
        self,
        config: AppConfig,
        capturer: FrameCapturer,
        vision: VisionEngine,
        templates: TemplateStore,
        window_manager: WindowManager,
        controller: SafeInputController,
        hotkey_state: HotkeyState,
        sleep_fn: Callable[[float], None] = time.sleep,
        monotonic_fn: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.capturer = capturer
        self.vision = vision
        self.templates = templates
        self.window_manager = window_manager
        self.controller = controller
        self.hotkey_state = hotkey_state
        self._sleep = sleep_fn
        self._monotonic = monotonic_fn

        self.state: FSMState = FSMState.CHECK_EDGE_WINDOW
        self.telemetry = RunTelemetry(start_time=self._monotonic())
        self.effective_roi: Optional[Rect] = None
        self.consecutive_errors: int = 0
        self.stall_count: int = 0
        self.empty_checks_after_refresh: int = 0
        self.last_refresh_ts: float = -1e9
        self.pending_batch_items: int = 0
        self.before_restore_frame: Optional[np.ndarray] = None
        self.last_frame: Optional[np.ndarray] = None
        self.last_matches: list[MatchResult] = []
        self.last_ocr: list[OCRToken] = []
        self.last_planned_target: Optional[MatchResult] = None

    def _effective_viewport_roi(self, win_rect: Rect) -> Optional[Rect]:
        calibrated = self.config.window.viewport_roi or self.templates.viewport_roi
        return self.window_manager.compute_effective_roi(win_rect, calibrated)

    def _save_diagnostic_frame(
        self,
        frame: Optional[np.ndarray],
        tag: str,
        matches: list[MatchResult] | None = None,
        planned: Optional[MatchResult] = None,
    ) -> Optional[Path]:
        if frame is None or frame.size == 0:
            return None
        logs_dir = Path(self.config.paths.logs_dir)
        logs_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        out_path = logs_dir / f"{tag}_{stamp}.png"
        annotated = self.vision.draw_debug_overlay(
            frame,
            matches or [],
            planned_target=planned,
            status_text=f"{self.state.value} | {tag}",
        )
        cv2.imwrite(str(out_path), annotated)
        logger.info("Saved diagnostic screenshot: %s", out_path)
        return out_path

    def _grab_viewport(self) -> np.ndarray:
        if self.effective_roi is None:
            raise SafetyViolationError("Effective Edge viewport ROI is not initialized.")
        frame = self.capturer.grab(self.effective_roi)
        self.last_frame = frame
        return frame

    def _record_transition(self, next_state: FSMState, action: str) -> FSMState:
        self.state = next_state
        self.telemetry.last_state = next_state.value
        self.telemetry.last_action = action
        return next_state

    def _has_any_item_controls(self, frame: np.ndarray) -> bool:
        """Return True if any OneDrive Recycle Bin file-list UI controls are visible."""
        checks = (
            ("restore_button", self.config.vision.match_threshold),
            ("name_header", self.config.vision.match_threshold),
            ("select_all_checkbox", self.config.vision.checkbox_threshold),
            ("row_checkbox", self.config.vision.checkbox_threshold),
        )
        for tmpl_name, thresh in checks:
            tmpl = self.templates.get(tmpl_name)
            if tmpl is not None and self.vision.match_best(frame, tmpl, threshold=thresh, label=tmpl_name) is not None:
                return True
        return False

    def _refresh_and_wait_for_reload(self, action_note: str) -> None:
        """Press F5 in Edge and wait until Recycle Bin list or empty state finishes loading."""
        self.controller.press_refresh()
        self.last_refresh_ts = self._monotonic()
        self.telemetry.refreshes += 1
        self.telemetry.last_action = action_note
        self._sleep(self.config.timing.after_refresh_wait_s)

        deadline = self._monotonic() + max(0.0, self.config.timing.page_load_timeout_s)
        while self._monotonic() < deadline:
            self.controller.check_failsafes()
            frame = self._grab_viewport()
            if self._has_any_item_controls(frame):
                return
            if self.vision.match_best(frame, self.templates.get("empty_bin_indicator"), label="empty_bin_indicator") is not None:
                return
            if self.vision.ocr_available:
                ocr_tokens = self.vision.extract_ocr(frame)
                if self.vision.has_empty_bin_text(ocr_tokens):
                    return
            self._sleep(0.20)

    def _handle_error(self, reason: str, frame: Optional[np.ndarray] = None) -> FSMState:
        self.consecutive_errors += 1
        self.telemetry.errors += 1
        self.telemetry.retries += 1
        logger.warning("FSM error (%d/%d): %s", self.consecutive_errors, self.config.safety.max_consecutive_errors, reason)
        self._save_diagnostic_frame(frame, "error", self.last_matches, self.last_planned_target)
        if self.consecutive_errors >= self.config.safety.max_consecutive_errors:
            self.telemetry.stop_reason = f"Aborted after {self.consecutive_errors} consecutive errors: {reason}"
            return self._record_transition(FSMState.ABORTED, self.telemetry.stop_reason)

        backoff = min(
            self.config.timing.backoff_max_s,
            self.config.timing.backoff_base_s * (2 ** (self.consecutive_errors - 1)),
        )
        self._sleep(backoff)
        return self._record_transition(FSMState.CHECK_EDGE_WINDOW, f"Recovered from error, retrying after {backoff:.1f}s")

    def step(self, observer: Optional[FrameObserver] = None) -> FSMState:
        """Execute a single deterministic FSM transition."""
        self.controller.check_failsafes()
        self.last_planned_target = None

        if self.state in {FSMState.DONE, FSMState.ABORTED}:
            return self.state

        if self.state == FSMState.CHECK_EDGE_WINDOW:
            win = self.window_manager.find_edge_onedrive_window()
            if win is None:
                return self._handle_error("Microsoft Edge OneDrive window not found.")
            if not self.controller.dry_run and self.config.window.require_foreground and not win.is_foreground:
                self.telemetry.last_action = "Waiting for Microsoft Edge focus"
                self._sleep(0.5)
                return self._record_transition(FSMState.CHECK_EDGE_WINDOW, "Paused: waiting for MS Edge foreground focus")

            roi = self._effective_viewport_roi(win.rect)
            if roi is None or roi.width <= 20 or roi.height <= 20:
                return self._handle_error("Invalid Edge viewport ROI.")
            self.effective_roi = roi
            return self._record_transition(FSMState.CHECK_EMPTY, f"Locked Edge window {win.title!r}")

        if self.state == FSMState.CHECK_EMPTY:
            frame = self._grab_viewport()
            matches: list[MatchResult] = []
            empty_match = self.vision.match_best(
                frame,
                self.templates.get("empty_bin_indicator"),
                label="empty_bin_indicator",
            )
            if empty_match is not None:
                matches.append(empty_match)

            has_controls = self._has_any_item_controls(frame)
            ocr_tokens: list[OCRToken] = []
            if empty_match is None and not has_controls and self.vision.ocr_available:
                ocr_tokens = self.vision.extract_ocr(frame)
            self.last_matches = matches
            self.last_ocr = ocr_tokens
            if observer:
                observer(frame, matches, ocr_tokens, None, "CHECK_EMPTY")

            no_items_by_header = (
                self.templates.get("name_header") is not None
                and not has_controls
            )
            looks_empty = (
                empty_match is not None
                or self.vision.has_empty_bin_text(ocr_tokens)
                or no_items_by_header
            )
            if looks_empty:
                if self.empty_checks_after_refresh < self.config.strategy.empty_confirm_refreshes:
                    self.empty_checks_after_refresh += 1
                    self._refresh_and_wait_for_reload(
                        f"Empty check {self.empty_checks_after_refresh}/{self.config.strategy.empty_confirm_refreshes}; refreshing to confirm"
                    )
                    return self._record_transition(
                        FSMState.CHECK_EDGE_WINDOW,
                        f"Refreshed to confirm empty ({self.empty_checks_after_refresh}/{self.config.strategy.empty_confirm_refreshes})",
                    )
                self.telemetry.stop_reason = "Recycle bin is empty."
                return self._record_transition(FSMState.DONE, "Recycle bin is empty")

            self.empty_checks_after_refresh = 0
            return self._record_transition(FSMState.SELECT_ITEMS, "Items present; moving to selection")

        if self.state == FSMState.SELECT_ITEMS:
            assert self.effective_roi is not None
            frame = self._grab_viewport()
            matches = []
            selected_count = 0

            # If Restore button is already visible & active, proceed directly to CLICK_RESTORE.
            restore_tmpl = self.templates.get("restore_button")
            existing_restore = self.vision.match_best(frame, restore_tmpl, label="restore_button")
            if existing_restore is not None and self.vision.is_button_enabled(frame, existing_restore.box):
                self.last_matches = [existing_restore]
                self.pending_batch_items = max(1, self.pending_batch_items)
                if observer:
                    observer(frame, [existing_restore], [], existing_restore, "SELECT_ITEMS (already selected)")
                return self._record_transition(FSMState.CLICK_RESTORE, "Restore button already active")

            if self.config.strategy.mode == "select_all":
                select_all_match = self.vision.match_best(
                    frame,
                    self.templates.get("select_all_checkbox"),
                    threshold=self.config.vision.checkbox_threshold,
                    label="select_all_checkbox",
                )
                if select_all_match is not None:
                    matches.append(select_all_match)
                    self.last_planned_target = select_all_match
                    if observer:
                        observer(frame, matches, [], select_all_match, "SELECT_ITEMS (select_all)")
                    self.controller.click_box(select_all_match.box, self.effective_roi, "select_all_checkbox")
                    selected_count = self.config.strategy.max_batch_size
                else:
                    # On onedrive.live.com, unchecked header circles are hidden until hovered;
                    # anchor off the visible 'Name' column header (~32px to its left).
                    name_hdr = self.vision.match_best(
                        frame,
                        self.templates.get("name_header"),
                        threshold=self.config.vision.match_threshold,
                        label="name_header",
                    )
                    if name_hdr is not None and name_hdr.box.left >= 44:
                        target_box = Rect(
                            left=name_hdr.box.left - 42,
                            top=max(0, name_hdr.box.center[1] - 10),
                            width=22,
                            height=20,
                        )
                        anchor_match = MatchResult(
                            label="select_all_hover_target",
                            box=target_box,
                            confidence=name_hdr.confidence,
                            scale=name_hdr.scale,
                        )
                        matches.extend([name_hdr, anchor_match])
                        self.last_planned_target = anchor_match
                        if observer:
                            observer(frame, matches, [], anchor_match, "SELECT_ITEMS (select_all via name_header)")
                        cx, cy = target_box.center
                        self.controller.move_relative(cx, cy, self.effective_roi, label="select_all_hover")
                        self._sleep(0.04)
                        self.controller.click_box(target_box, self.effective_roi, "select_all_from_name_header")
                        selected_count = self.config.strategy.max_batch_size
            else:
                row_tmpl = self.templates.get("row_checkbox")
                checkboxes = self.vision.detect_checkboxes(frame, row_tmpl, label="row_checkbox")

                # OneDrive rows often hide checkboxes until mouse hovers over the left selection column.
                if not checkboxes and self.config.strategy.hover_sweep_enabled and not self.controller.dry_run:
                    sweep_x = int(self.effective_roi.width * self.config.strategy.hover_sweep_x_ratio)
                    steps = max(2, self.config.strategy.hover_sweep_steps)
                    for idx in range(1, steps):
                        sweep_y = int(self.effective_roi.height * (0.18 + 0.72 * (idx / steps)))
                        self.controller.move_relative(sweep_x, sweep_y, self.effective_roi, label="hover_sweep")
                        self._sleep(0.06)
                        probe = self._grab_viewport()
                        found = self.vision.detect_checkboxes(probe, row_tmpl, label="row_checkbox")
                        if found:
                            frame = probe
                            checkboxes = found
                            break

                batch = checkboxes[: max(1, self.config.strategy.max_batch_size)]
                matches.extend(batch)
                if batch:
                    self.last_planned_target = batch[0]
                    if observer:
                        observer(frame, matches, [], batch[0], f"SELECT_ITEMS ({len(batch)} rows)")
                    if self.config.strategy.use_shift_click_range and len(batch) >= 2:
                        self.controller.click_box(batch[0].box, self.effective_roi, "row_checkbox_first")
                        self._sleep(0.08)
                        self.controller.click_box(batch[-1].box, self.effective_roi, "row_checkbox_last", shift=True)
                    else:
                        for idx, cb in enumerate(batch):
                            self.controller.click_box(cb.box, self.effective_roi, f"row_checkbox_{idx}")
                    selected_count = len(batch)

            self.last_matches = matches
            if selected_count == 0:
                if observer:
                    observer(frame, matches, [], None, "SELECT_ITEMS (no items found)")
                return self._record_transition(FSMState.SCROLL_OR_REFRESH, "No selectable items visible")

            self.pending_batch_items = selected_count
            self._sleep(self.config.timing.after_select_wait_s)
            return self._record_transition(FSMState.CLICK_RESTORE, f"Selected {selected_count} item(s)")

        if self.state == FSMState.CLICK_RESTORE:
            assert self.effective_roi is not None
            frame = self._grab_viewport()
            restore_match = self.vision.match_best(
                frame,
                self.templates.get("restore_button"),
                label="restore_button",
            )
            if restore_match is None:
                if self.controller.dry_run:
                    self.telemetry.stop_reason = (
                        "Dry-run simulated selection; select 1 item in Edge to also preview Restore click."
                    )
                    return self._record_transition(FSMState.DONE, self.telemetry.stop_reason)
                self._save_diagnostic_frame(frame, "restore_missing")
                return self._record_transition(FSMState.SCROLL_OR_REFRESH, "Restore button not found after selection")

            ok, reason = self.vision.verify_restore_target(
                frame,
                restore_match.box,
                required_labels=self.config.safety.required_restore_labels,
                forbidden_labels=self.config.safety.forbidden_button_labels,
                allow_restore_all=self.config.strategy.allow_restore_all,
            )
            self.last_matches = [restore_match]
            self.last_planned_target = restore_match
            if observer:
                observer(frame, [restore_match], [], restore_match, f"CLICK_RESTORE ({reason})")

            if not ok:
                self._save_diagnostic_frame(frame, "blocked_click", [restore_match], restore_match)
                return self._handle_error(f"Safety guardrail blocked click: {reason}", frame=frame)

            self.before_restore_frame = frame.copy()
            self.controller.click_box(restore_match.box, self.effective_roi, "restore_button")
            self.consecutive_errors = 0

            if self.controller.dry_run:
                self.telemetry.batches_completed += 1
                self.telemetry.estimated_items_restored += self.pending_batch_items
                self.telemetry.stop_reason = "Dry-run completed one simulated detection and restore cycle."
                return self._record_transition(FSMState.DONE, "Dry-run simulated Restore click")

            self._sleep(self.config.timing.after_restore_click_wait_s)
            return self._record_transition(FSMState.HANDLE_DIALOGS, "Clicked Restore; checking for dialogs")

        if self.state == FSMState.HANDLE_DIALOGS:
            assert self.effective_roi is not None
            deadline = self._monotonic() + self.config.timing.dialog_wait_timeout_s
            conflict_key = f"conflict_{self.config.strategy.conflict_action}"

            while self._monotonic() <= deadline:
                self.controller.check_failsafes()
                frame = self._grab_viewport()
                ocr_tokens = self.vision.extract_ocr(frame)
                self.last_ocr = ocr_tokens

                if self.vision.has_error_or_throttle_text(ocr_tokens):
                    return self._handle_error("OneDrive error or rate-limit banner detected.", frame=frame)

                confirm_match = self.vision.match_best(
                    frame,
                    self.templates.get("confirm_restore_button"),
                    threshold=self.config.vision.dialog_threshold,
                    label="confirm_restore_button",
                )
                conflict_match = self.vision.match_best(
                    frame,
                    self.templates.get(conflict_key),
                    threshold=self.config.vision.dialog_threshold,
                    label=conflict_key,
                )

                chosen_dialog: Optional[MatchResult] = None
                if confirm_match is not None and conflict_match is not None:
                    chosen_dialog = (
                        confirm_match if confirm_match.confidence >= conflict_match.confidence else conflict_match
                    )
                elif confirm_match is not None:
                    chosen_dialog = confirm_match
                elif conflict_match is not None:
                    chosen_dialog = conflict_match

                if chosen_dialog is not None:
                    self.last_matches = [chosen_dialog]
                    self.last_planned_target = chosen_dialog
                    if observer:
                        observer(frame, [chosen_dialog], ocr_tokens, chosen_dialog, f"HANDLE_DIALOGS ({chosen_dialog.label})")
                    self.controller.click_box(chosen_dialog.box, self.effective_roi, chosen_dialog.label)
                    if chosen_dialog.label == "confirm_restore_button":
                        self.telemetry.confirmations_handled += 1
                    else:
                        self.telemetry.conflicts_handled += 1
                    self._sleep(self.config.timing.dialog_poll_interval_s)
                    continue

                # If Restoring toast appears or frame already shifted, move directly to WAIT_FOR_COMPLETION.
                toast_match = self.vision.match_best(
                    frame,
                    self.templates.get("restoring_toast"),
                    label="restoring_toast",
                )
                if toast_match is not None or self.vision.has_restoring_text(ocr_tokens):
                    return self._record_transition(FSMState.WAIT_FOR_COMPLETION, "Restoring progress active")

                if self.before_restore_frame is not None:
                    if self.vision.compute_frame_delta(self.before_restore_frame, frame) >= 0.008:
                        break
                if (
                    self.templates.get("confirm_restore_button") is None
                    and self.templates.get(conflict_key) is None
                    and self.vision.match_best(frame, self.templates.get("restore_button"), label="restore_button") is None
                ):
                    break
                self._sleep(self.config.timing.dialog_poll_interval_s)

            return self._record_transition(FSMState.WAIT_FOR_COMPLETION, "Dialog phase cleared")

        if self.state == FSMState.WAIT_FOR_COMPLETION:
            deadline = self._monotonic() + self.config.timing.completion_timeout_s
            saw_restoring = False

            while self._monotonic() <= deadline:
                self.controller.check_failsafes()
                frame = self._grab_viewport()
                toast_match = self.vision.match_best(
                    frame,
                    self.templates.get("restoring_toast"),
                    label="restoring_toast",
                )
                ocr_tokens = self.vision.extract_ocr(frame)
                self.last_ocr = ocr_tokens

                if self.vision.has_error_or_throttle_text(ocr_tokens):
                    return self._handle_error("OneDrive restore error detected during completion wait.", frame=frame)

                is_restoring_now = toast_match is not None or self.vision.has_restoring_text(ocr_tokens)
                if is_restoring_now:
                    saw_restoring = True
                    if observer:
                        observer(frame, [toast_match] if toast_match else [], ocr_tokens, None, "WAIT_FOR_COMPLETION (restoring)")
                    self._sleep(self.config.timing.completion_poll_interval_s)
                    continue

                delta = (
                    self.vision.compute_frame_delta(self.before_restore_frame, frame)
                    if self.before_restore_frame is not None
                    else 1.0
                )
                empty_now = (
                    self.vision.match_best(frame, self.templates.get("empty_bin_indicator"), label="empty_bin_indicator")
                    is not None
                    or self.vision.has_empty_bin_text(ocr_tokens)
                )
                restore_still_visible = (
                    self.vision.match_best(frame, self.templates.get("restore_button"), label="restore_button")
                    is not None
                )
                if saw_restoring or delta >= 0.015 or empty_now or not restore_still_visible:
                    self.telemetry.batches_completed += 1
                    self.telemetry.estimated_items_restored += self.pending_batch_items
                    self.pending_batch_items = 0
                    self.stall_count = 0
                    self.consecutive_errors = 0
                    self.empty_checks_after_refresh = 0
                    if self.config.strategy.refresh_after_batch:
                        self._refresh_and_wait_for_reload(
                            f"Batch #{self.telemetry.batches_completed} restored; refreshing for next batch"
                        )
                        return self._record_transition(
                            FSMState.CHECK_EDGE_WINDOW,
                            f"Batch #{self.telemetry.batches_completed} restored + refreshed",
                        )
                    return self._record_transition(
                        FSMState.CHECK_EDGE_WINDOW,
                        f"Batch #{self.telemetry.batches_completed} restored",
                    )

                self._sleep(self.config.timing.completion_poll_interval_s)

            # Timed out waiting for completion
            self._save_diagnostic_frame(self.last_frame, "completion_timeout")
            self.pending_batch_items = 0
            return self._record_transition(FSMState.SCROLL_OR_REFRESH, "Completion wait timed out")

        if self.state == FSMState.SCROLL_OR_REFRESH:
            assert self.effective_roi is not None
            self.stall_count += 1
            now = self._monotonic()
            if (
                self.stall_count >= self.config.safety.max_stalls_before_refresh
                and (now - self.last_refresh_ts) >= self.config.safety.refresh_cooldown_seconds
            ):
                self.stall_count = 0
                self._refresh_and_wait_for_reload("Refreshed Edge tab after stalls")
                return self._record_transition(FSMState.CHECK_EDGE_WINDOW, "Refreshed Edge tab after stalls")

            self.controller.scroll_inside_roi(self.effective_roi)
            self._sleep(self.config.timing.scroll_wait_s)
            return self._record_transition(FSMState.CHECK_EDGE_WINDOW, f"Scrolled viewport (stall={self.stall_count})")

        return self.state

    def run(
        self,
        max_batches: Optional[int] = None,
        max_steps: Optional[int] = None,
        observer: Optional[FrameObserver] = None,
    ) -> RunTelemetry:
        """Run the FSM loop until DONE, ABORTED, or max_batches/max_steps reached."""
        steps = 0
        while self.state not in {FSMState.DONE, FSMState.ABORTED}:
            if max_steps is not None and steps >= max_steps:
                self.telemetry.stop_reason = f"Reached max_steps={max_steps}."
                break
            if max_batches is not None and self.telemetry.batches_completed >= max_batches:
                self.telemetry.stop_reason = f"Reached max_batches={max_batches}."
                self._record_transition(FSMState.DONE, self.telemetry.stop_reason)
                break

            if self.hotkey_state.stop_requested:
                self.telemetry.stop_reason = "Emergency stop hotkey activated."
                self._record_transition(FSMState.ABORTED, self.telemetry.stop_reason)
                break

            if self.hotkey_state.is_paused:
                self.telemetry.last_action = "Paused (press F9 to resume)"
                self._sleep(0.25)
                continue

            try:
                self.step(observer=observer)
            except EmergencyStopError as exc:
                self.telemetry.stop_reason = str(exc)
                self._record_transition(FSMState.ABORTED, self.telemetry.stop_reason)
                break
            except SafetyViolationError as exc:
                self.telemetry.last_action = f"Safety pause: {exc}"
                logger.warning("Safety guard triggered: %s", exc)
                self._sleep(0.75)
                self._record_transition(FSMState.CHECK_EDGE_WINDOW, self.telemetry.last_action)
            steps += 1

        return self.telemetry
