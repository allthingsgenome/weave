"""Starter workspace templates for `seq2initiation`."""

from __future__ import annotations

from pathlib import Path

TEMPLATE_DIR = Path(__file__).resolve().parent
TEMPLATE_FILES = ("train.py", "predict.py")

__all__ = ["TEMPLATE_DIR", "TEMPLATE_FILES"]
