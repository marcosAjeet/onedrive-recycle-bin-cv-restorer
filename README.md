# OneDrive Recycle Bin CV Auto-Restorer

A **DPI-aware Computer Vision (CV) + UI automation** tool in Python for Windows that automatically restores all files from the **OneDrive Personal (`onedrive.live.com`) Recycle Bin** in **Microsoft Edge**—without hardcoded pixel coordinates.

---

## Why This Project Was Made

When you accidentally delete a large folder (such as a project with thousands of `node_modules` files) in **OneDrive Personal (`onedrive.live.com`)**, restoring it manually from the web Recycle Bin is painful:

- **No reliable mass-restore for thousands of items:** OneDrive Personal's web Recycle Bin loads items in batches (~100 items at a time), and "Restore all items" is often unavailable or fails/stalls on very large bins.
- **Hover-only UI controls:** Row and header selection checkboxes stay hidden until hovered, and the **`Restore`** button only appears after items are selected.
- **Stale SPA state after restoring:** After restoring a batch, the Recycle Bin page often needs a browser refresh (`F5`) to load the next batch—and can even briefly display `"Your recycle bin is empty"` before the next page of deleted items appears.
- **High misclick risk:** **`Delete`** and **`Empty recycle bin`** sit directly next to **`Restore`** in the command bar.

This tool solves all four problems using OpenCV template matching, optional OCR text verification, Edge window/ROI locking, and a resilient Finite State Machine (FSM) that keeps selecting, restoring, refreshing, and double-checking empty state until every file is recovered.

---

## Features & Safety Guardrails

- **Zero Hardcoded Coordinates:** Locates UI targets dynamically via OpenCV `TM_CCOEFF_NORMED` matching (`vision.py`) and user-calibrated templates.
- **Destructive-Button Protection:** Explicitly blocks clicking any control whose OCR text matches `"delete"`, `"empty recycle bin"`, `"empty"`, `"permanently"`, or `"restore all"` (unless `allow_restore_all: true`).
- **Window & Viewport ROI Lock:** Tracks the Microsoft Edge OneDrive window via Win32 `EnumWindows` + `msedge.exe` process verification and clamps all mouse actions strictly inside the calibrated webpage ROI (excluding Edge tabs, address bar, and taskbar).
- **Per-Monitor DPI Awareness (Windows 10/11):** Calls `SetProcessDpiAwarenessContext(-4)` at startup so screen capture coordinates and OS click coordinates align 1:1 on 100% / 125% / 150% display scaling.
- **Resilient Screen Capture & Headless-OpenCV Support:** Captures via `mss` with automatic fallback to `PIL.ImageGrab` and Win32 `BitBlt(SRCCOPY)`; includes a dedicated-thread **Tkinter + Pillow** ROI snipping wizard and `--debug-view` preview so it works even with headless OpenCV builds.
- **Auto-Refresh Loop & Empty Confirmation:** Automatically presses `F5` after each batch restores (`refresh_after_batch: true`) and performs confirmation refreshes (`empty_confirm_refreshes: 2`) before declaring the Recycle Bin empty.
- **Instant Safety Controls:**
  - **`F9`**: Global Pause / Resume
  - **`F12`** or moving the cursor to the **top-left corner `(0, 0)`**: Immediate Emergency Stop

---

## Architecture & State Machine

```text
main.py (CLI + Rich Live Dashboard + Thread-Safe PreviewWindow)
  ├── models.py          Typed dataclasses (Rect, MatchResult, AppConfig, RunTelemetry)
  ├── config.yaml        Thresholds, batch strategy, safety blocklists, timings, hotkeys
  ├── calibrate.py       Interactive Edge viewport ROI & template snipping wizard
  ├── vision.py          mss/PIL/Win32 capture, OpenCV matching, NMS, OCR safety guard
  ├── controller.py      Win32 DPI awareness, Edge window lock, ROI clamping, hotkeys
  └── state_machine.py   Resilient 7-state FSM + diagnostic screenshots in logs/
```

### Finite State Machine (`state_machine.py`)

```mermaid
stateDiagram-v2
    [*] --> CHECK_EDGE_WINDOW
    CHECK_EDGE_WINDOW --> CHECK_EMPTY: Edge OneDrive active + ROI locked
    CHECK_EDGE_WINDOW --> CHECK_EDGE_WINDOW: Waiting for Edge focus
    CHECK_EMPTY --> SELECT_ITEMS: Items present
    CHECK_EMPTY --> CHECK_EDGE_WINDOW: Looks empty -> F5 confirm refresh
    CHECK_EMPTY --> DONE: Confirmed empty after N refreshes
    SELECT_ITEMS --> CLICK_RESTORE: Selected via Name header / checkboxes
    SELECT_ITEMS --> SCROLL_OR_REFRESH: No controls visible
    CLICK_RESTORE --> HANDLE_DIALOGS: Safety guard passed & Restore clicked
    CLICK_RESTORE --> CHECK_EDGE_WINDOW: Guardrail blocked -> backoff retry
    HANDLE_DIALOGS --> WAIT_FOR_COMPLETION: Confirmation / conflict handled or cleared
    WAIT_FOR_COMPLETION --> CHECK_EDGE_WINDOW: Restored -> F5 reload next batch
    WAIT_FOR_COMPLETION --> SCROLL_OR_REFRESH: Timed out
    SCROLL_OR_REFRESH --> CHECK_EDGE_WINDOW: Scrolled or F5 refreshed
    DONE --> [*]
```

---

## Project Structure

| File / Folder | Purpose |
|---|---|
| `main.py` | CLI entry point (`--calibrate`, `--watch`, `--dry-run`, `--run`) and live `rich` telemetry table |
| `config.yaml` | Window matching keywords, CV thresholds, `select_all` / `row_batch` mode, timings, hotkeys |
| `calibrate.py` | Interactive ROI and template capture wizard (`--calibrate`, `--only <template>`) |
| `vision.py` | Screen capture (`mss` / `PIL` / Win32), multi-scale `matchTemplate`, NMS, OCR verification |
| `controller.py` | Windows DPI setup, `msedge.exe` window locking, ROI validation, global `F9`/`F12` hotkeys |
| `state_machine.py` | 7-state restore/refresh FSM, dialog/conflict handling, failure screenshot logging |
| `models.py` | Typed geometry (`Rect`), configuration loader (`load_config`), and telemetry models |
| `templates/` | Calibrated UI PNG templates and `calibration.json` |
| `tests/` | Unit test suite (`pytest`) for CV matching, NMS, ROI safety, and FSM transitions |

---

## How to Run

### 1. Prerequisites & Installation
- **OS:** Windows 10 / 11
- **Python:** 3.10+
- **Browser:** Microsoft Edge signed into `https://onedrive.live.com/recycle`

```powershell
git clone <your-repo-url>
cd autoclick
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> **Note:** `rapidocr-onnxruntime` provides built-in OCR verification without needing a separate Tesseract installation. To use Tesseract instead, set `vision.ocr_engine: "pytesseract"` in `config.yaml`.

### 2. Recommended Microsoft Edge Settings
1. Open `https://onedrive.live.com/recycle` in Microsoft Edge.
2. Set browser zoom to **100%** (`Ctrl + 0`).
3. Collapse the right-side Edge Copilot / Sidebar so the viewport is unobstructed.
4. Disable **Sleeping tabs** for `onedrive.live.com` (`edge://settings/system`) for long unattended runs.

### 3. Calibrate Templates (~2 Minutes)
If you change monitor scaling, browser zoom, or Light/Dark mode, re-run calibration:

```powershell
python main.py --calibrate
```

- **Step 1:** Drag a box around the OneDrive Recycle Bin webpage area (below the top Search bar, above the Windows taskbar) and press `Enter`/`Space`.
- **Step 2:** Snip each prompted UI element (`ESC` or `s` skips optional dialog templates):
  - `name_header` / `select_all_checkbox` / `row_checkbox`
  - `restore_button` (select 1 file first so **Restore** appears in the command bar)
  - Optional: `confirm_restore_button`, `conflict_keep_both`, `conflict_replace`, `conflict_skip`, `restoring_toast`, `empty_bin_indicator`
- Re-capture a single template anytime:
  ```powershell
  python main.py --calibrate --only conflict_keep_both
  ```

### 4. Preview & Run Safely

1. **Read-only live CV overlay (`Q` or `ESC` to close):**
   ```powershell
   python main.py --watch
   ```
2. **Dry-run simulation (no real clicks):**
   ```powershell
   python main.py --dry-run --debug-view
   ```
3. **Test a small live run (2 batches) — keep Edge in the foreground:**
   ```powershell
   python main.py --run --max-batches 2
   ```
4. **Run continuously until the entire Recycle Bin is restored:**
   ```powershell
   python main.py --run
   ```

---

## Running Unit Tests

```powershell
python -m pytest tests -v --tb=short
```

---

## Troubleshooting

- **Clicks miss after changing display scaling or theme:** Re-run `python main.py --calibrate` at your current Windows DPI scaling and Light/Dark theme.
- **Script pauses with `"Waiting for Microsoft Edge focus"`:** Click anywhere inside the Edge `Recycle Bin - OneDrive` window so it is the foreground window.
- **OneDrive reloads slowly after `F5`:** Increase `timing.after_refresh_wait_s` or `timing.page_load_timeout_s` in `config.yaml`.
- **Inspecting unexpected UI states:** Annotated diagnostic screenshots and logs are automatically saved in `logs/`.
