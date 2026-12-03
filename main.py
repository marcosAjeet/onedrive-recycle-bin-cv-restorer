"""CLI entry point for OneDrive Personal Recycle Bin CV Auto-Restorer."""

from __future__ import annotations

import argparse
from datetime import datetime
import logging
from pathlib import Path
import sys
import threading
import time
from typing import Optional
import cv2
import numpy as np
from rich.console import Console
from rich.live import Live
from rich.table import Table

from calibrate import run_calibration
from controller import (
    HotkeyListener,
    HotkeyState,
    SafeInputController,
    WindowManager,
    enable_windows_dpi_awareness,
)
from models import AppConfig, MatchResult, OCRToken, RunTelemetry, load_config
from state_machine import OneDriveRestoreFSM
from vision import (
    ScreenCapturer,
    TemplateStore,
    VisionEngine,
    has_cv2_highgui,
    safe_destroy_windows,
)


class PreviewWindow:
    """Thread-safe non-blocking CV overlay window (Tkinter runs on its own event thread)."""

    def __init__(self, title: str = "OneDrive CV Debug View") -> None:
        self.title = title
        self.closed = False
        self._use_cv2 = has_cv2_highgui()
        self._lock = threading.Lock()
        self._pending_image: Optional[np.ndarray] = None
        self._thread: Optional[threading.Thread] = None
        self._tk_img = None

    def _start_tk_thread(self) -> None:
        if self._thread is not None:
            return
        self._thread = threading.Thread(target=self._tk_loop, daemon=True)
        self._thread.start()

    def _tk_loop(self) -> None:
        import tkinter as tk
        from PIL import Image, ImageTk

        root = tk.Tk()
        root.title(self.title)
        disp_w, disp_h = 640, 360
        scr_w = root.winfo_screenwidth()
        scr_h = root.winfo_screenheight()
        # Place in bottom-right so it never covers OneDrive's top-left Restore/Name controls.
        pos_x = max(0, scr_w - disp_w - 24)
        pos_y = max(0, scr_h - disp_h - 72)
        root.geometry(f"{disp_w}x{disp_h}+{pos_x}+{pos_y}")

        lbl = tk.Label(root, bg="#111111")
        lbl.pack(fill="both", expand=True)

        def on_close(_event: object = None) -> None:
            self.closed = True
            root.destroy()

        root.bind("<KeyPress-q>", on_close)
        root.bind("<Escape>", on_close)
        root.protocol("WM_DELETE_WINDOW", on_close)

        def poll() -> None:
            if self.closed:
                try:
                    root.destroy()
                except Exception:
                    pass
                return
            frame: Optional[np.ndarray] = None
            with self._lock:
                if self._pending_image is not None:
                    frame = self._pending_image
                    self._pending_image = None
            if frame is not None and frame.size > 0:
                img_h, img_w = frame.shape[:2]
                scale = min(1.0, disp_w / img_w, disp_h / img_h)
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                pil_img = Image.fromarray(rgb)
                if scale != 1.0:
                    pil_img = pil_img.resize(
                        (max(1, int(round(img_w * scale))), max(1, int(round(img_h * scale)))),
                        Image.Resampling.BILINEAR,
                    )
                self._tk_img = ImageTk.PhotoImage(pil_img, master=root)
                lbl.configure(image=self._tk_img)
            root.after(50, poll)

        root.after(30, poll)
        try:
            root.mainloop()
        except Exception:
            self.closed = True

    def show(self, image: np.ndarray) -> bool:
        """Queue frame for rendering; return False if user closed the window."""
        if self.closed:
            return False
        if self._use_cv2:
            cv2.imshow(self.title, image)
            key = cv2.waitKey(1) & 0xFF
            if key in {ord("q"), 27}:
                self.closed = True
                return False
            return True

        with self._lock:
            self._pending_image = image.copy()
        self._start_tk_thread()
        return not self.closed

    def close(self) -> None:
        self.closed = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=0.5)
        safe_destroy_windows()


def _configure_logging(logs_dir: str) -> Path:
    log_root = Path(logs_dir)
    log_root.mkdir(parents=True, exist_ok=True)
    log_file = log_root / f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        handlers=[
            logging.FileHandler(log_file, encoding="utf-8"),
        ],
    )
    return log_file


def _build_telemetry_table(telemetry: RunTelemetry, paused: bool, dry_run: bool) -> Table:
    title = "OneDrive Recycle Bin CV Auto-Restorer [DRY-RUN]" if dry_run else "OneDrive Recycle Bin CV Auto-Restorer"
    table = Table(title=title, expand=True)
    table.add_column("Metric", style="cyan", no_wrap=True)
    table.add_column("Value", style="white")
    table.add_row("FSM State", telemetry.last_state)
    table.add_row("Status", "[yellow]PAUSED (F9)[/yellow]" if paused else "[green]ACTIVE[/green]")
    table.add_row("Batches Restored", str(telemetry.batches_completed))
    table.add_row("Est. Items Restored", str(telemetry.estimated_items_restored))
    table.add_row("Confirmations / Conflicts", f"{telemetry.confirmations_handled} / {telemetry.conflicts_handled}")
    table.add_row("Retries / Refreshes", f"{telemetry.retries} / {telemetry.refreshes}")
    table.add_row("Elapsed", f"{telemetry.elapsed_seconds:.1f}s")
    table.add_row("Last Action", telemetry.last_action)
    if telemetry.stop_reason:
        table.add_row("Stop Reason", telemetry.stop_reason)
    return table


def _run_watch_mode(
    config: AppConfig,
    capturer: ScreenCapturer,
    vision: VisionEngine,
    templates: TemplateStore,
    win_mgr: WindowManager,
) -> None:
    """Continuously render live CV detections without clicking (press 'q' or ESC to quit)."""
    print("Live CV Debug Watch mode started. Press 'q' or ESC in the preview window to exit.")
    preview = PreviewWindow("OneDrive CV Debug View")
    try:
        while True:
            win = win_mgr.find_edge_onedrive_window()
            if win is None:
                blank = np.zeros((240, 640, 3), dtype=np.uint8)
                cv2.putText(
                    blank,
                    "Waiting for Microsoft Edge OneDrive window...",
                    (20, 120),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.65,
                    (0, 220, 255),
                    2,
                )
                if not preview.show(blank):
                    break
            else:
                roi = win_mgr.compute_effective_roi(win.rect, config.window.viewport_roi or templates.viewport_roi)
                if roi is not None and roi.width > 10 and roi.height > 10:
                    frame = capturer.grab(roi)
                    matches: list[MatchResult] = []
                    for name in templates.available_names():
                        tmpl = templates.get(name)
                        thresh = config.vision.checkbox_threshold if "checkbox" in name else config.vision.match_threshold
                        matches.extend(vision.match_template(frame, tmpl, threshold=thresh, label=name))
                    ocr_tokens = vision.extract_ocr(frame)
                    overlay = vision.draw_debug_overlay(
                        frame,
                        matches,
                        ocr_tokens=ocr_tokens,
                        status_text=f"WATCH | Matches: {len(matches)} | OCR: {len(ocr_tokens)} | Press Q/ESC to quit",
                    )
                    if not preview.show(overlay):
                        break
            time.sleep(0.25)
    finally:
        preview.close()


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CV-powered autoclicker for restoring files from OneDrive Personal (onedrive.live.com) in MS Edge."
    )
    parser.add_argument("--config", default="config.yaml", help="Path to YAML configuration file.")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--calibrate", action="store_true", help="Launch interactive Edge viewport & template calibration.")
    mode.add_argument("--dry-run", action="store_true", help="Simulate CV detection & FSM decisions without clicking.")
    mode.add_argument("--run", action="store_true", help="Run live OneDrive Recycle Bin auto-restoration.")
    mode.add_argument("--watch", action="store_true", help="Continuously preview live CV detections without running FSM.")
    parser.add_argument("--only", default=None, help="With --calibrate, capture only a specific template name.")
    parser.add_argument("--debug-view", action="store_true", help="Show live bounding-box overlay window.")
    parser.add_argument("--max-batches", type=int, default=None, help="Stop cleanly after N restored batches.")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    log_path = _configure_logging(config.paths.logs_dir)

    if args.calibrate:
        run_calibration(config, config_path=args.config, only=args.only)
        return 0

    enable_windows_dpi_awareness()
    console = Console()
    capturer = ScreenCapturer()
    templates = TemplateStore(config.paths.templates_dir, config.paths.calibration_file)
    templates.load()
    vision = VisionEngine(config.vision)
    win_mgr = WindowManager(config.window.title_keywords, config.window.browser_keywords)
    preview = PreviewWindow("OneDrive CV Debug View") if args.debug_view else None

    try:
        if args.watch:
            _run_watch_mode(config, capturer, vision, templates, win_mgr)
            return 0

        if not templates.available_names():
            console.print("[red]No calibrated templates found in templates/. Run `python main.py --calibrate` first.[/red]")
            return 2

        hotkey_state = HotkeyState()
        hotkeys = HotkeyListener(
            hotkey_state,
            pause_key=config.hotkeys.pause_resume,
            stop_key=config.hotkeys.emergency_stop,
        )
        hotkeys.start()
        controller = SafeInputController(
            config=config,
            window_manager=win_mgr,
            hotkey_state=hotkey_state,
            dry_run=args.dry_run,
        )
        fsm = OneDriveRestoreFSM(
            config=config,
            capturer=capturer,
            vision=vision,
            templates=templates,
            window_manager=win_mgr,
            controller=controller,
            hotkey_state=hotkey_state,
        )

        def debug_observer(
            frame: np.ndarray,
            matches: list[MatchResult],
            ocr_tokens: list[OCRToken],
            planned: Optional[MatchResult],
            status: str,
        ) -> None:
            if preview is None:
                return
            overlay = vision.draw_debug_overlay(frame, matches, ocr_tokens=ocr_tokens, planned_target=planned, status_text=status)
            preview.show(overlay)

        console.print(
            f"[cyan]Starting {'DRY-RUN' if args.dry_run else 'LIVE'} session[/cyan] | "
            f"Pause: {config.hotkeys.pause_resume.upper()} | Emergency Stop: {config.hotkeys.emergency_stop.upper()} | "
            f"Log: {log_path}"
        )

        with Live(_build_telemetry_table(fsm.telemetry, hotkey_state.is_paused, args.dry_run), console=console, refresh_per_second=4) as live:
            def combined_observer(
                frame: np.ndarray,
                matches: list[MatchResult],
                ocr_tokens: list[OCRToken],
                planned: Optional[MatchResult],
                status: str,
            ) -> None:
                debug_observer(frame, matches, ocr_tokens, planned, status)
                live.update(_build_telemetry_table(fsm.telemetry, hotkey_state.is_paused, args.dry_run))

            telemetry = fsm.run(max_batches=args.max_batches, observer=combined_observer)
            live.update(_build_telemetry_table(telemetry, hotkey_state.is_paused, args.dry_run))

        console.print(f"\n[bold]Finished:[/bold] {telemetry.stop_reason or fsm.state.value}")
        hotkeys.stop()
        return 0 if fsm.state.value != "ABORTED" else 1
    finally:
        if preview is not None:
            preview.close()
        safe_destroy_windows()
        capturer.close()


if __name__ == "__main__":
    sys.exit(main())
