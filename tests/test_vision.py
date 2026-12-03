"""Unit tests for multi-scale CV template matching, NMS, delta detection, and OCR safety guards."""

from __future__ import annotations

import cv2
import numpy as np

from models import MatchResult, OCRToken, Rect, VisionConfig
from mss.exception import ScreenShotError
from vision import ScreenCapturer, VisionEngine, non_max_suppression, safe_destroy_windows


def _make_checkbox_template(size: int = 20) -> np.ndarray:
    tmpl = np.full((size, size, 3), 245, dtype=np.uint8)
    center = (size // 2, size // 2)
    cv2.circle(tmpl, center, size // 2 - 3, (120, 120, 120), 2)
    cv2.circle(tmpl, center, 3, (200, 110, 40), -1)
    return tmpl


def _make_button_template(w: int = 90, h: int = 32) -> np.ndarray:
    btn = np.full((h, w, 3), (212, 120, 0), dtype=np.uint8)
    cv2.rectangle(btn, (1, 1), (w - 2, h - 2), (255, 255, 255), 1)
    cv2.putText(btn, "Restore", (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
    return btn


def test_non_max_suppression_suppresses_overlaps() -> None:
    m1 = MatchResult("cb", Rect(10, 10, 20, 20), confidence=0.95)
    m2 = MatchResult("cb", Rect(12, 11, 20, 20), confidence=0.88)  # heavy overlap
    m3 = MatchResult("cb", Rect(10, 60, 20, 20), confidence=0.91)  # distinct row
    kept = non_max_suppression([m2, m3, m1], iou_threshold=0.35)
    assert len(kept) == 2
    assert kept[0].confidence == 0.95
    assert kept[1].box.top == 60


def test_detect_checkboxes_multi_row_and_multi_scale() -> None:
    frame = np.full((420, 600, 3), 255, dtype=np.uint8)
    base_cb = _make_checkbox_template(20)
    scaled_cb = cv2.resize(base_cb, (22, 22), interpolation=cv2.INTER_LINEAR)  # 1.1x scale

    positions = [(30, 80), (30, 140), (30, 200), (30, 260)]
    for x, y in positions:
        frame[y : y + 22, x : x + 22] = scaled_cb

    engine = VisionEngine(VisionConfig(checkbox_threshold=0.82, scales=[0.9, 1.0, 1.1]))
    matches = engine.detect_checkboxes(frame, base_cb)
    assert len(matches) == 4
    assert [m.box.top for m in matches] == sorted(m.box.top for m in matches)
    for m, (px, py) in zip(matches, positions):
        assert abs(m.box.left - px) <= 3
        assert abs(m.box.top - py) <= 3


def test_verify_restore_target_blocks_destructive_labels() -> None:
    frame = np.full((200, 500, 3), 255, dtype=np.uint8)
    box = Rect(40, 40, 100, 32)

    # Simulate OCR seeing "Empty recycle bin" -> must be blocked
    danger_ocr = lambda _img: [OCRToken("Empty recycle bin", Rect(5, 5, 80, 20), 0.96)]
    engine_danger = VisionEngine(VisionConfig(ocr_min_confidence=0.5), ocr_backend=danger_ocr)
    ok, reason = engine_danger.verify_restore_target(
        frame,
        box,
        required_labels=["restore"],
        forbidden_labels=["delete", "empty recycle bin", "empty", "permanently"],
        allow_restore_all=False,
    )
    assert not ok
    assert "empty recycle bin" in reason.lower()

    # Simulate OCR seeing "Delete" -> must be blocked
    delete_ocr = lambda _img: [OCRToken("Delete", Rect(5, 5, 50, 20), 0.95)]
    engine_delete = VisionEngine(VisionConfig(ocr_min_confidence=0.5), ocr_backend=delete_ocr)
    ok_del, _ = engine_delete.verify_restore_target(
        frame,
        box,
        required_labels=["restore"],
        forbidden_labels=["delete", "empty recycle bin"],
    )
    assert not ok_del

    # Simulate OCR seeing "Restore all items" when allow_restore_all=False -> must be blocked
    restore_all_ocr = lambda _img: [OCRToken("Restore all items", Rect(5, 5, 90, 20), 0.94)]
    engine_all = VisionEngine(VisionConfig(ocr_min_confidence=0.5), ocr_backend=restore_all_ocr)
    ok_all, _ = engine_all.verify_restore_target(
        frame,
        box,
        required_labels=["restore"],
        forbidden_labels=["delete"],
        allow_restore_all=False,
    )
    assert not ok_all

    # Allowed when OCR confirms "Restore"
    safe_ocr = lambda _img: [OCRToken("Restore", Rect(5, 5, 60, 20), 0.97)]
    engine_safe = VisionEngine(VisionConfig(ocr_min_confidence=0.5), ocr_backend=safe_ocr)
    ok_safe, reason_safe = engine_safe.verify_restore_target(
        frame,
        box,
        required_labels=["restore"],
        forbidden_labels=["delete", "empty recycle bin"],
        allow_restore_all=False,
    )
    assert ok_safe
    assert "restore" in reason_safe.lower()


def test_button_match_and_frame_delta() -> None:
    btn = _make_button_template()
    frame_a = np.full((200, 400, 3), 240, dtype=np.uint8)
    frame_a[20 : 20 + btn.shape[0], 50 : 50 + btn.shape[1]] = btn

    engine = VisionEngine(VisionConfig(match_threshold=0.85, scales=[1.0]))
    match = engine.match_best(frame_a, btn, label="restore_button")
    assert match is not None
    assert engine.is_button_enabled(frame_a, match.box)
    assert engine.compute_frame_delta(frame_a, frame_a.copy()) == 0.0

    frame_b = frame_a.copy()
    frame_b[80:160, 50:300] = 40
    assert engine.compute_frame_delta(frame_a, frame_b) > 0.15


def test_screen_capturer_falls_back_when_mss_fails(monkeypatch) -> None:
    class BrokenMSS:
        monitors = [{"left": 0, "top": 0, "width": 100, "height": 100}]

        def grab(self, _mon):
            raise ScreenShotError("Windows graphics function failed: BitBlt: The handle is invalid.")

        def close(self) -> None:
            pass

    monkeypatch.setattr("vision._create_mss", lambda: BrokenMSS())
    expected = np.full((50, 80, 3), 123, dtype=np.uint8)
    monkeypatch.setattr(ScreenCapturer, "_grab_pil", staticmethod(lambda _r: expected))

    capturer = ScreenCapturer()
    try:
        out = capturer.grab(Rect(0, 0, 80, 50))
        assert out.shape == (50, 80, 3)
        assert int(out[0, 0, 0]) == 123
    finally:
        capturer.close()


def test_safe_destroy_windows_does_not_raise_on_headless() -> None:
    safe_destroy_windows()

