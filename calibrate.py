"""Interactive calibration wizard for Edge viewport ROI and OneDrive UI templates."""

from __future__ import annotations

import logging
import time
from typing import Optional
import cv2
import numpy as np
import yaml

from controller import WindowManager, enable_windows_dpi_awareness
from models import AppConfig, Rect
from vision import (
    ScreenCapturer,
    TemplateStore,
    VisionEngine,
    has_cv2_highgui,
    safe_destroy_windows,
)

logger = logging.getLogger(__name__)

TEMPLATE_SPECS: list[tuple[str, str]] = [
    ("select_all_checkbox", "Table header 'Select all' circular checkbox (or ESC to skip)"),
    ("row_checkbox", "Single row circular checkbox (hover a row first if needed; ESC to skip)"),
    ("restore_button", "Top command bar 'Restore' button (select 1 file first so 'Restore' is visible)"),
    ("confirm_restore_button", "Confirmation modal 'Restore'/'Yes' button (if visible, else ESC to skip)"),
    ("conflict_keep_both", "Conflict modal 'Keep both' button (if visible, else ESC to skip)"),
    ("conflict_replace", "Conflict modal 'Replace' button (if visible, else ESC to skip)"),
    ("conflict_skip", "Conflict modal 'Skip' button (if visible, else ESC to skip)"),
    ("restoring_toast", "Progress banner/toast 'Restoring...' (if visible, else ESC to skip)"),
    ("empty_bin_indicator", "'Your recycle bin is empty' text/banner (if visible, else ESC to skip)"),
]


def _select_roi_tk(title: str, image: np.ndarray) -> Optional[Rect]:
    """Cross-platform Tkinter + PIL ROI snipping window (works even on headless OpenCV)."""
    import tkinter as tk
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title(f"{title} — Drag box, ENTER/SPACE to confirm, ESC to skip")
    root.attributes("-topmost", True)

    img_h, img_w = image.shape[:2]
    max_w = max(400, root.winfo_screenwidth() - 120)
    max_h = max(300, root.winfo_screenheight() - 160)
    scale = min(1.0, max_w / img_w, max_h / img_h)
    disp_w = max(1, int(round(img_w * scale)))
    disp_h = max(1, int(round(img_h * scale)))

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    if scale != 1.0:
        pil_img = pil_img.resize((disp_w, disp_h), Image.Resampling.LANCZOS)
    tk_img = ImageTk.PhotoImage(pil_img, master=root)

    status_var = tk.StringVar(value="Click and drag a rectangle. Press ENTER/SPACE to confirm or ESC to skip.")
    tk.Label(root, textvariable=status_var, bg="#181818", fg="#f0f0f0", padx=8, pady=4).pack(fill="x")

    canvas = tk.Canvas(root, width=disp_w, height=disp_h, cursor="crosshair", highlightthickness=0)
    canvas.pack()
    canvas.create_image(0, 0, anchor="nw", image=tk_img)

    state: dict[str, object] = {"start": None, "rect_id": None, "result": None}

    def on_down(event: tk.Event) -> None:
        state["start"] = (event.x, event.y)
        if state["rect_id"] is not None:
            canvas.delete(state["rect_id"])  # type: ignore[arg-type]
            state["rect_id"] = None

    def on_drag(event: tk.Event) -> None:
        start = state["start"]
        if not isinstance(start, tuple):
            return
        x0, y0 = start
        x1 = max(0, min(disp_w, event.x))
        y1 = max(0, min(disp_h, event.y))
        if state["rect_id"] is not None:
            canvas.delete(state["rect_id"])  # type: ignore[arg-type]
        state["rect_id"] = canvas.create_rectangle(x0, y0, x1, y1, outline="#00ff66", width=2)
        orig_w = int(round(abs(x1 - x0) / scale))
        orig_h = int(round(abs(y1 - y0) / scale))
        status_var.set(f"Selection: {orig_w}x{orig_h}px — ENTER/SPACE to confirm, ESC to skip")
        state["box_disp"] = (min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1))

    def on_confirm(_event: tk.Event | None = None) -> None:
        box_disp = state.get("box_disp")
        if isinstance(box_disp, tuple):
            x0, y0, x1, y1 = box_disp
            rx = max(0, int(round(x0 / scale)))
            ry = max(0, int(round(y0 / scale)))
            rw = min(img_w - rx, int(round((x1 - x0) / scale)))
            rh = min(img_h - ry, int(round((y1 - y0) / scale)))
            if rw > 2 and rh > 2:
                state["result"] = Rect(left=rx, top=ry, width=rw, height=rh)
        root.quit()

    def on_cancel(_event: tk.Event | None = None) -> None:
        state["result"] = None
        root.quit()

    canvas.bind("<ButtonPress-1>", on_down)
    canvas.bind("<B1-Motion>", on_drag)
    root.bind("<Return>", on_confirm)
    root.bind("<space>", on_confirm)
    root.bind("<Escape>", on_cancel)
    root.protocol("WM_DELETE_WINDOW", on_cancel)

    root.focus_force()
    root.mainloop()
    root.destroy()
    res = state["result"]
    return res if isinstance(res, Rect) else None


def _show_preview_brief(title: str, image: np.ndarray, duration_ms: int = 1200) -> None:
    if has_cv2_highgui():
        cv2.imshow(title, image)
        cv2.waitKey(duration_ms)
        cv2.destroyWindow(title)
        return

    import tkinter as tk
    from PIL import Image, ImageTk

    root = tk.Tk()
    root.title(title)
    root.attributes("-topmost", True)
    img_h, img_w = image.shape[:2]
    scale = min(1.0, max(400, root.winfo_screenwidth() - 120) / img_w, max(300, root.winfo_screenheight() - 160) / img_h)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)
    if scale != 1.0:
        pil_img = pil_img.resize((max(1, int(round(img_w * scale))), max(1, int(round(img_h * scale)))), Image.Resampling.LANCZOS)
    tk_img = ImageTk.PhotoImage(pil_img, master=root)
    lbl = tk.Label(root, image=tk_img)
    lbl.pack()
    root.after(duration_ms, root.destroy)
    root.mainloop()


def _select_roi_from_image(title: str, image: np.ndarray) -> Optional[Rect]:
    """Show ROI selector using OpenCV HighGUI if built, otherwise Tkinter."""
    if has_cv2_highgui():
        cv2.namedWindow(title, cv2.WINDOW_NORMAL)
        rx, ry, rw, rh = cv2.selectROI(title, image, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow(title)
        if rw <= 0 or rh <= 0:
            return None
        return Rect(left=int(rx), top=int(ry), width=int(rw), height=int(rh))
    return _select_roi_tk(title, image)


def _persist_viewport_roi_to_yaml(config_path: str, roi: Rect) -> None:
    try:
        with open(config_path, "r", encoding="utf-8") as handle:
            data = yaml.safe_load(handle) or {}
        if isinstance(data, dict):
            data.setdefault("window", {})["viewport_roi"] = roi.to_dict()
            with open(config_path, "w", encoding="utf-8") as handle:
                yaml.safe_dump(data, handle, sort_keys=False)
    except Exception as exc:
        logger.warning("Could not update %s with viewport_roi: %s", config_path, exc)


def run_calibration(
    config: AppConfig,
    config_path: str = "config.yaml",
    only: Optional[str] = None,
) -> None:
    """Guide the user through calibrating Edge viewport ROI and UI element templates."""
    enable_windows_dpi_awareness()
    capturer = ScreenCapturer()
    templates = TemplateStore(config.paths.templates_dir, config.paths.calibration_file)
    templates.load()
    vision = VisionEngine(config.vision)
    win_mgr = WindowManager(config.window.title_keywords, config.window.browser_keywords)

    try:
        input(
            "Open Microsoft Edge on https://onedrive.live.com -> Recycle bin (List view, 100% zoom), "
            "then press Enter to capture..."
        )
        win = win_mgr.find_edge_onedrive_window()
        base_rect = win.rect if win is not None else capturer.primary_monitor_rect()
        if win is None:
            print("[WARN] Could not auto-detect an Edge OneDrive window; capturing full primary monitor.")
            print("       If another window is covering Edge, minimize it in the next 2 seconds...")
            time.sleep(2.0)
        else:
            print(f"[INFO] Detected Edge window: {win.title!r} at {win.rect}")
            win_mgr.bring_to_foreground(win.hwnd)
            time.sleep(0.45)

        viewport_roi = config.window.viewport_roi or templates.viewport_roi
        if only is None or viewport_roi is None:
            win_frame = capturer.grab(base_rect)
            print("\nStep 1: Draw a box covering ONLY the OneDrive webpage viewport (exclude Edge tabs/address bar/sidebar). Press ENTER/SPACE to confirm.")
            rel_roi = _select_roi_from_image("Calibrate Edge Viewport ROI", win_frame)
            if rel_roi is not None:
                viewport_roi = rel_roi.offset_by(base_rect.left, base_rect.top)
                _persist_viewport_roi_to_yaml(config_path, viewport_roi)
                print(f"[OK] Saved viewport_roi = {viewport_roi}")
            elif viewport_roi is None:
                viewport_roi = win_mgr.compute_effective_roi(base_rect, None)
                print(f"[INFO] Using fallback viewport_roi = {viewport_roi}")

        assert viewport_roi is not None
        specs = [spec for spec in TEMPLATE_SPECS if only is None or spec[0] == only]
        if not specs:
            valid = ", ".join(name for name, _ in TEMPLATE_SPECS)
            raise ValueError(f"Unknown template name {only!r}. Valid options: {valid}")

        for name, instruction in specs:
            print(f"\n[{name}] {instruction}")
            resp = input("Press Enter to grab fresh viewport frame (or type 's' + Enter to skip): ").strip().lower()
            if resp == "s":
                continue

            if win is not None:
                win_mgr.bring_to_foreground(win.hwnd)
                time.sleep(0.35)
            vp_frame = capturer.grab(viewport_roi)
            box = _select_roi_from_image(f"Snip template: {name}", vp_frame)
            if box is None:
                print(f"[SKIP] Skipped {name}")
                continue

            crop = vp_frame[box.top : box.bottom, box.left : box.right]
            out_path = templates.save_template(name, crop)

            thresh = config.vision.checkbox_threshold if "checkbox" in name else config.vision.match_threshold
            matches = vision.match_template(vp_frame, crop, threshold=thresh, label=name)
            top_conf = matches[0].confidence if matches else 0.0
            print(f"[OK] Saved {out_path} ({crop.shape[1]}x{crop.shape[0]}px) | Live matches: {len(matches)} (top conf={top_conf:.3f})")

            preview = vision.draw_debug_overlay(vp_frame, matches, status_text=f"Preview: {name} ({len(matches)} matches)")
            _show_preview_brief("Calibration Preview", preview, duration_ms=1200)

        cal_path = templates.save_calibration(viewport_roi)
        print(f"\nCalibration complete! Metadata saved to {cal_path}")
    finally:
        safe_destroy_windows()
        capturer.close()
