"""Windows DPI awareness, MS Edge window locking, global hotkeys, and ROI-clamped input control."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import logging
import random
import sys
import threading
import time
from typing import Optional, Protocol

from models import AppConfig, Rect, WindowInfo

logger = logging.getLogger(__name__)


class SafetyViolationError(RuntimeError):
    """Raised when an input action attempts to click outside the locked Edge viewport ROI or focus is lost."""


class EmergencyStopError(RuntimeError):
    """Raised when the global emergency stop hotkey or corner failsafe is triggered."""


def enable_windows_dpi_awareness() -> bool:
    """Enable Per-Monitor DPI awareness v2 so mss and OS click coordinates align 1:1."""
    if sys.platform != "win32":
        return False
    try:
        # DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2 = -4
        result = ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
        if result:
            return True
    except Exception:
        pass
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
        return True
    except Exception:
        pass
    try:
        return bool(ctypes.windll.user32.SetProcessDPIAware())
    except Exception:
        return False


class WindowManager:
    """Finds and tracks the Microsoft Edge window running OneDrive Recycle Bin."""

    def __init__(self, title_keywords: list[str], browser_keywords: list[str]) -> None:
        self.title_keywords = [k.lower() for k in title_keywords]
        self.browser_keywords = [k.lower() for k in browser_keywords]

    def list_windows(self) -> list[WindowInfo]:
        """Enumerate visible desktop windows using Win32 API (or pygetwindow fallback)."""
        if sys.platform == "win32":
            return self._list_windows_win32()
        return self._list_windows_pygetwindow()

    def _list_windows_pygetwindow(self) -> list[WindowInfo]:
        try:
            import pygetwindow as gw  # type: ignore

            active = gw.getActiveWindow()
            results: list[WindowInfo] = []
            for win in gw.getAllWindows():
                if not win.title or win.width <= 0 or win.height <= 0:
                    continue
                is_fg = active is not None and win._hWnd == getattr(active, "_hWnd", None)
                results.append(
                    WindowInfo(
                        hwnd=int(getattr(win, "_hWnd", 0)),
                        title=str(win.title),
                        rect=Rect(int(win.left), int(win.top), int(win.width), int(win.height)),
                        is_foreground=is_fg,
                    )
                )
            return results
        except Exception:
            return []

    def _list_windows_win32(self) -> list[WindowInfo]:
        user32 = ctypes.windll.user32
        fg_hwnd = user32.GetForegroundWindow()
        windows: list[WindowInfo] = []

        WNDENUMPROC = ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)

        def _get_process_name(hwnd: int) -> str:
            PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
            pid = wintypes.DWORD(0)
            user32.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
            if not pid.value:
                return ""
            handle = ctypes.windll.kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid.value)
            if not handle:
                return ""
            try:
                size = wintypes.DWORD(260)
                buf = ctypes.create_unicode_buffer(260)
                if ctypes.windll.kernel32.QueryFullProcessImageNameW(handle, 0, buf, ctypes.byref(size)):
                    return buf.value.rsplit("\\", 1)[-1]
                return ""
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)

        def callback(hwnd: int, _lparam: int) -> bool:
            if not user32.IsWindowVisible(hwnd) or user32.IsIconic(hwnd):
                return True
            length = user32.GetWindowTextLengthW(hwnd)
            if length <= 0:
                return True
            buf = ctypes.create_unicode_buffer(length + 1)
            user32.GetWindowTextW(hwnd, buf, length + 1)
            title = buf.value.strip()
            if not title:
                return True
            rect_struct = wintypes.RECT()
            if not user32.GetWindowRect(hwnd, ctypes.byref(rect_struct)):
                return True
            width = rect_struct.right - rect_struct.left
            height = rect_struct.bottom - rect_struct.top
            if width <= 0 or height <= 0:
                return True
            windows.append(
                WindowInfo(
                    hwnd=int(hwnd),
                    title=title,
                    rect=Rect(int(rect_struct.left), int(rect_struct.top), int(width), int(height)),
                    is_foreground=(hwnd == fg_hwnd),
                    process_name=_get_process_name(hwnd),
                )
            )
            return True

        user32.EnumWindows(WNDENUMPROC(callback), 0)
        return windows

    def find_edge_onedrive_window(self) -> Optional[WindowInfo]:
        """Return matching visible Edge OneDrive window, preferring foreground match."""
        candidates: list[WindowInfo] = []
        for win in self.list_windows():
            title_low = win.title.lower()
            has_title_kw = any(kw in title_low for kw in self.title_keywords) if self.title_keywords else True
            has_browser_kw = any(kw in title_low for kw in self.browser_keywords) if self.browser_keywords else True
            is_edge_proc = win.process_name.lower() == "msedge.exe"
            if has_title_kw and (has_browser_kw or is_edge_proc):
                candidates.append(win)

        if not candidates:
            return None
        candidates.sort(key=lambda w: (w.is_foreground, w.rect.area), reverse=True)
        return candidates[0]

    @staticmethod
    def bring_to_foreground(hwnd: int) -> bool:
        """Restore and bring a Win32 window handle to the foreground."""
        if sys.platform != "win32" or hwnd <= 0:
            return False
        user32 = ctypes.windll.user32
        SW_RESTORE = 9
        try:
            if user32.IsIconic(hwnd):
                user32.ShowWindow(hwnd, SW_RESTORE)
            return bool(user32.SetForegroundWindow(hwnd))
        except Exception:
            return False

    @staticmethod
    def compute_effective_roi(window_rect: Rect, calibrated_roi: Optional[Rect]) -> Optional[Rect]:
        """Clamp calibrated viewport ROI inside the live Edge window bounds."""
        if calibrated_roi is not None:
            return calibrated_roi.intersect(window_rect)

        # Uncalibrated fallback: strip Edge top chrome (~105 px) and 8 px side/bottom margins.
        top_chrome = min(105, max(0, window_rect.height // 5))
        margin = 8
        width = max(0, window_rect.width - 2 * margin)
        height = max(0, window_rect.height - top_chrome - margin)
        if width <= 0 or height <= 0:
            return None
        return Rect(
            left=window_rect.left + margin,
            top=window_rect.top + top_chrome,
            width=width,
            height=height,
        )


class HotkeyState:
    """Thread-safe pause/resume and emergency-stop flags."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._paused = False
        self._stop_requested = False

    @property
    def is_paused(self) -> bool:
        with self._lock:
            return self._paused

    @property
    def stop_requested(self) -> bool:
        with self._lock:
            return self._stop_requested

    def toggle_pause(self) -> bool:
        with self._lock:
            self._paused = not self._paused
            return self._paused

    def set_paused(self, paused: bool) -> None:
        with self._lock:
            self._paused = paused

    def request_stop(self) -> None:
        with self._lock:
            self._stop_requested = True


class HotkeyListener:
    """Global F9 (Pause/Resume) and F12 (Emergency Stop) listener with Win32 fallback."""

    _VK_MAP = {
        "f8": 0x77,
        "f9": 0x78,
        "f10": 0x79,
        "f11": 0x7A,
        "f12": 0x7B,
        "esc": 0x1B,
    }

    def __init__(self, state: HotkeyState, pause_key: str = "f9", stop_key: str = "f12") -> None:
        self.state = state
        self.pause_key = pause_key.lower()
        self.stop_key = stop_key.lower()
        self._pynput_listener = None
        self._thread: Optional[threading.Thread] = None
        self._shutdown = threading.Event()

    def start(self) -> None:
        try:
            from pynput import keyboard  # type: ignore

            hotkeys = {
                f"<{self.pause_key}>": self.state.toggle_pause,
                f"<{self.stop_key}>": self.state.request_stop,
            }
            self._pynput_listener = keyboard.GlobalHotKeys(hotkeys)
            self._pynput_listener.daemon = True
            self._pynput_listener.start()
            return
        except Exception as exc:
            logger.debug("pynput GlobalHotKeys unavailable (%s); using Win32 polling fallback.", exc)

        if sys.platform == "win32":
            self._thread = threading.Thread(target=self._poll_win32, daemon=True)
            self._thread.start()

    def _poll_win32(self) -> None:
        user32 = ctypes.windll.user32
        vk_pause = self._VK_MAP.get(self.pause_key, 0x78)
        vk_stop = self._VK_MAP.get(self.stop_key, 0x7B)
        prev_pause = False
        while not self._shutdown.is_set() and not self.state.stop_requested:
            if user32.GetAsyncKeyState(vk_stop) & 0x8000:
                self.state.request_stop()
                break
            pause_down = bool(user32.GetAsyncKeyState(vk_pause) & 0x8000)
            if pause_down and not prev_pause:
                self.state.toggle_pause()
            prev_pause = pause_down
            time.sleep(0.08)

    def stop(self) -> None:
        self._shutdown.set()
        if self._pynput_listener is not None:
            try:
                self._pynput_listener.stop()
            except Exception:
                pass


class InputBackend(Protocol):
    def get_cursor_pos(self) -> tuple[int, int]: ...
    def move_to(self, x: int, y: int) -> None: ...
    def click(self, x: int, y: int, shift: bool = False) -> None: ...
    def scroll(self, amount: int) -> None: ...
    def press_f5(self) -> None: ...


class DesktopInputBackend:
    """Concrete mouse/keyboard driver using pyautogui if available, else Win32 API."""

    def __init__(self) -> None:
        try:
            import pyautogui  # type: ignore

            pyautogui.FAILSAFE = True
            pyautogui.PAUSE = 0.0
            self._pyautogui = pyautogui
        except Exception:
            self._pyautogui = None

    def get_cursor_pos(self) -> tuple[int, int]:
        if self._pyautogui is not None:
            pos = self._pyautogui.position()
            return (int(pos.x), int(pos.y))
        if sys.platform == "win32":
            pt = wintypes.POINT()
            ctypes.windll.user32.GetCursorPos(ctypes.byref(pt))
            return (int(pt.x), int(pt.y))
        return (100, 100)

    def move_to(self, x: int, y: int) -> None:
        if self._pyautogui is not None:
            self._pyautogui.moveTo(x, y, duration=0.0)
            return
        if sys.platform == "win32":
            ctypes.windll.user32.SetCursorPos(int(x), int(y))

    def click(self, x: int, y: int, shift: bool = False) -> None:
        if self._pyautogui is not None:
            if shift:
                self._pyautogui.keyDown("shift")
                try:
                    self._pyautogui.click(x, y)
                finally:
                    self._pyautogui.keyUp("shift")
            else:
                self._pyautogui.click(x, y)
            return

        if sys.platform == "win32":
            user32 = ctypes.windll.user32
            VK_SHIFT = 0x10
            KEYEVENTF_KEYUP = 0x0002
            MOUSEEVENTF_LEFTDOWN = 0x0002
            MOUSEEVENTF_LEFTUP = 0x0004
            user32.SetCursorPos(int(x), int(y))
            time.sleep(0.02)
            if shift:
                user32.keybd_event(VK_SHIFT, 0, 0, 0)
            try:
                user32.mouse_event(MOUSEEVENTF_LEFTDOWN, 0, 0, 0, 0)
                time.sleep(0.02)
                user32.mouse_event(MOUSEEVENTF_LEFTUP, 0, 0, 0, 0)
            finally:
                if shift:
                    user32.keybd_event(VK_SHIFT, 0, KEYEVENTF_KEYUP, 0)

    def scroll(self, amount: int) -> None:
        if self._pyautogui is not None:
            self._pyautogui.scroll(int(amount))
            return
        if sys.platform == "win32":
            MOUSEEVENTF_WHEEL = 0x0800
            ctypes.windll.user32.mouse_event(MOUSEEVENTF_WHEEL, 0, 0, int(amount), 0)

    def press_f5(self) -> None:
        if self._pyautogui is not None:
            self._pyautogui.press("f5")
            return
        if sys.platform == "win32":
            user32 = ctypes.windll.user32
            VK_F5 = 0x74
            KEYEVENTF_KEYUP = 0x0002
            user32.keybd_event(VK_F5, 0, 0, 0)
            time.sleep(0.03)
            user32.keybd_event(VK_F5, 0, KEYEVENTF_KEYUP, 0)


class SafeInputController:
    """Enforces Edge window focus, ROI bounds clamping, corner failsafe, and dry-run mode."""

    def __init__(
        self,
        config: AppConfig,
        window_manager: WindowManager,
        hotkey_state: HotkeyState,
        backend: Optional[InputBackend] = None,
        dry_run: bool = False,
        rng: Optional[random.Random] = None,
    ) -> None:
        self.config = config
        self.window_manager = window_manager
        self.hotkey_state = hotkey_state
        self.backend = backend or DesktopInputBackend()
        self.dry_run = dry_run
        self._rng = rng or random.Random()
        self.action_log: list[str] = []

    def check_failsafes(self) -> None:
        """Raise EmergencyStopError if stop hotkey or top-left corner failsafe is active."""
        if self.hotkey_state.stop_requested:
            raise EmergencyStopError("Emergency stop hotkey activated.")
        if not self.dry_run:
            cx, cy = self.backend.get_cursor_pos()
            if cx <= 2 and cy <= 2:
                self.hotkey_state.request_stop()
                raise EmergencyStopError("Corner failsafe triggered (cursor at top-left).")

    def ensure_edge_ready(self) -> tuple[WindowInfo, Rect]:
        """Verify Edge OneDrive window is present, active (if required), and has valid ROI."""
        self.check_failsafes()
        win = self.window_manager.find_edge_onedrive_window()
        if win is None:
            raise SafetyViolationError("Microsoft Edge OneDrive Recycle Bin window not found.")
        if self.config.window.require_foreground and not win.is_foreground:
            raise SafetyViolationError(f"Window {win.title!r} is not in the foreground.")
        roi = self.window_manager.compute_effective_roi(win.rect, self.config.window.viewport_roi)
        if roi is None or roi.width <= 20 or roi.height <= 20:
            raise SafetyViolationError("Effective Edge viewport ROI is invalid or empty.")
        return (win, roi)

    def validate_screen_point(self, x: int, y: int, effective_roi: Rect) -> tuple[int, int]:
        """Assert (x, y) lies strictly inside effective_roi with safety margin."""
        margin = self.config.safety.roi_edge_margin_px
        if not effective_roi.contains(x, y, margin=margin):
            raise SafetyViolationError(
                f"Target point ({x}, {y}) is outside Edge viewport ROI {effective_roi} (margin={margin}px)."
            )
        return (x, y)

    def _random_delay(self) -> None:
        if self.dry_run:
            return
        low = self.config.timing.action_delay_min_s
        high = max(low, self.config.timing.action_delay_max_s)
        time.sleep(self._rng.uniform(low, high))

    def _pick_box_screen_point(self, box: Rect, effective_roi: Rect) -> tuple[int, int]:
        # Sample inside inner 50% of matched box so clicks stay away from box edges.
        dx_lim = max(0, box.width // 4)
        dy_lim = max(0, box.height // 4)
        cx, cy = box.center
        rel_x = cx + (self._rng.randint(-dx_lim, dx_lim) if dx_lim > 0 else 0)
        rel_y = cy + (self._rng.randint(-dy_lim, dy_lim) if dy_lim > 0 else 0)
        abs_x = effective_roi.left + rel_x
        abs_y = effective_roi.top + rel_y
        return self.validate_screen_point(abs_x, abs_y, effective_roi)

    def click_box(self, box: Rect, effective_roi: Rect, label: str, shift: bool = False) -> tuple[int, int]:
        """Click inside a viewport-relative box after validating Edge focus and ROI bounds."""
        self.check_failsafes()
        if not self.dry_run:
            self.ensure_edge_ready()
        sx, sy = self._pick_box_screen_point(box, effective_roi)
        msg = f"{'[DRY-RUN] ' if self.dry_run else ''}click({label}) at ({sx}, {sy}) shift={shift}"
        self.action_log.append(msg)
        logger.info(msg)
        if not self.dry_run:
            self.backend.move_to(sx, sy)
            self._random_delay()
            self.backend.click(sx, sy, shift=shift)
        return (sx, sy)

    def move_relative(self, rel_x: int, rel_y: int, effective_roi: Rect, label: str = "hover") -> tuple[int, int]:
        """Move cursor inside the Edge viewport ROI (e.g. for hover-reveal checkboxes)."""
        self.check_failsafes()
        abs_x, abs_y = self.validate_screen_point(
            effective_roi.left + rel_x,
            effective_roi.top + rel_y,
            effective_roi,
        )
        msg = f"{'[DRY-RUN] ' if self.dry_run else ''}move({label}) to ({abs_x}, {abs_y})"
        self.action_log.append(msg)
        if not self.dry_run:
            self.backend.move_to(abs_x, abs_y)
        return (abs_x, abs_y)

    def scroll_inside_roi(self, effective_roi: Rect, amount: Optional[int] = None) -> None:
        """Scroll inside the center of the Edge viewport ROI."""
        self.check_failsafes()
        if not self.dry_run:
            self.ensure_edge_ready()
        cx, cy = effective_roi.center
        self.validate_screen_point(cx, cy, effective_roi)
        scroll_amt = self.config.timing.scroll_amount if amount is None else amount
        msg = f"{'[DRY-RUN] ' if self.dry_run else ''}scroll({scroll_amt}) at ({cx}, {cy})"
        self.action_log.append(msg)
        logger.info(msg)
        if not self.dry_run:
            self.backend.move_to(cx, cy)
            time.sleep(0.05)
            self.backend.scroll(scroll_amt)

    def press_refresh(self) -> None:
        """Trigger browser F5 refresh inside the locked Edge window."""
        self.check_failsafes()
        if not self.dry_run:
            self.ensure_edge_ready()
        msg = f"{'[DRY-RUN] ' if self.dry_run else ''}press(F5)"
        self.action_log.append(msg)
        logger.info(msg)
        if not self.dry_run:
            self.backend.press_f5()
