"""Проверяет геометрию, метрики из лекции и правило одной пары.
Две одинаковые рамки модели не дают два истинных совпадения.
"""

import pytest

from ml.eval_summary import best_threshold, summarize
from ml.metrics import Observation, iou, prf

BOX = (0.0, 0.0, 0.5, 0.5)


def test_iou():
    assert iou(BOX, BOX) == 1
    assert iou(BOX, (0.6, 0.6, 1, 1)) == 0


def test_prf():
    assert tuple(round(value, 2) for value in prf(70, 20, 30)) == (0.78, 0.70, 0.74)
    assert prf(0, 0, 0) == (0, 0, 0)


def test_duplicate_prediction():
    frames = [Observation("val_oi", "", [(0, BOX)], [(0, 0.9, BOX), (0, 0.2, BOX)])]
    result = summarize(frames, 0.1)
    assert result["map50"] == pytest.approx(1.0)
    assert result["by_class"]["apple"]["fp"] == 1
    assert result["count_mae"] == 0.25
    assert result["exact_counts"] == 0
    assert summarize(frames, 0.5)["exact_counts"] == 1
    assert best_threshold(frames)[0] == 0.9
