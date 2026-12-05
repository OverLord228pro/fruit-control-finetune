"""Проверяет разбор русской накладной и четыре статуса сверки.
Сомнительная груша остаётся за пределами рабочего счёта.
"""

import pytest

from backend.app.compare import LESS, MATCH, MORE, RETAKE, compare
from backend.app.parser import parse_invoice
from backend.app.schemas import Counts


@pytest.mark.parametrize("text", [
    "4 яблока, 5 бананов, 3 груши, 2 апельсина",
    "1 ЯБЛОКО и 3 яблока; 5 бананов\n3 груши 2 апельсина",
    "4 яблок, 5 банана, 3 груш, 2 апельсинов",
])
def test_parser(text):
    assert parse_invoice(text) == Counts(apple=4, banana=5, pear=3, orange=2)


@pytest.mark.parametrize("text", ["", "2 лимона", "-1 банан", "2яблока", "3 груши,", "и 1 яблоко"])
def test_bad_invoice(text):
    with pytest.raises(ValueError):
        parse_invoice(text)


def test_compare(detection):
    items = compare(Counts(banana=2), detection)
    assert [item.status for item in items] == [MORE, LESS, RETAKE, MATCH]
    assert items[2].found == 0 and items[2].uncertain == 1
    assert compare(Counts(pear=1), detection)[2].status == LESS
