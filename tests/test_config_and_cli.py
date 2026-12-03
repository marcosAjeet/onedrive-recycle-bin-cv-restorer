"""Unit tests for config.yaml loading, project artifacts, and CLI argument parsing."""

from __future__ import annotations

from pathlib import Path
import py_compile
import pytest

from main import parse_args
from models import load_config


ROOT = Path(__file__).resolve().parent.parent


def test_config_and_docs_exist_and_parse() -> None:
    cfg = load_config(ROOT / "config.yaml")
    assert cfg.strategy.mode in {"row_batch", "select_all"}
    assert cfg.strategy.conflict_action == "keep_both"
    assert "delete" in [lbl.lower() for lbl in cfg.safety.forbidden_button_labels]
    assert "OneDrive" in cfg.window.title_keywords
    assert "Edge" in cfg.window.browser_keywords

    assert (ROOT / "requirements.txt").exists()
    readme_text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "--calibrate" in readme_text
    assert "--dry-run" in readme_text
    assert "--run" in readme_text


def test_cli_modes_and_python_syntax() -> None:
    args_dry = parse_args(["--dry-run", "--debug-view", "--max-batches", "2"])
    assert args_dry.dry_run is True
    assert args_dry.debug_view is True
    assert args_dry.max_batches == 2

    args_cal = parse_args(["--calibrate", "--only", "restore_button"])
    assert args_cal.calibrate is True
    assert args_cal.only == "restore_button"

    for module_name in ("models.py", "vision.py", "controller.py", "state_machine.py", "calibrate.py", "main.py"):
        py_compile.compile(str(ROOT / module_name), doraise=True)

    with pytest.raises(SystemExit):
        parse_args([])
