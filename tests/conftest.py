"""Shared fixtures for the reconstruct CLI and ONNX backend tests."""

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from sfm_rotations import pipeline


@pytest.fixture
def fake_reconstructor(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """
    Подмена reconstruction-фабрики pipeline: считает вызовы, позы — единичные.

    geometry не импортируется вообще (тяжёлые pycolmap/LightGlue).
    Ключи dict-состояния: calls (списки путей каждого кластера), fail (Exception или None).
    """
    state: dict[str, Any] = {"calls": [], "fail": None}

    class FakeReconstructor:
        def __init__(self, config: object, device: str):
            self.config = config

        def reconstruct(self, paths: list[Path], embeddings: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            state["calls"].append([str(p) for p in paths])
            if state["fail"] is not None:
                raise state["fail"]
            return np.tile(np.eye(3), (len(paths), 1, 1)), np.zeros((len(paths), 3))

    monkeypatch.setattr(pipeline, "_make_reconstructor", lambda config, device: FakeReconstructor(config, device))
    return state
