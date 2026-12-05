"""Разбирает русские формы названий фруктов из накладной.
Повторяющиеся позиции складывает, неизвестные строки сообщает пользователю.
"""

import re

from backend.app.schemas import Counts

FORMS = {
    "apple": ("яблоко", "яблока", "яблок"),
    "banana": ("банан", "банана", "бананов"),
    "pear": ("груша", "груши", "груш"),
    "orange": ("апельсин", "апельсина", "апельсинов"),
}
FRUIT = {form: name for name, forms in FORMS.items() for form in forms}
PAIR = re.compile(r"([0-9]+)\s+([а-яё]+)")
SEPARATOR = re.compile(r"(?:\s*[,;]\s*|\s*\n\s*|\s+(?:и\s+)?)")


def parse_invoice(text: str) -> Counts:
    text = text.strip().lower()
    totals = dict.fromkeys(FORMS, 0)
    position = 0
    if not text:
        raise ValueError("Введите накладную, например «4 яблока, 3 груши»")
    while position < len(text):
        pair = PAIR.match(text, position)
        if not pair or pair[2] not in FRUIT:
            raise ValueError(f"Не удалось разобрать позицию «{text[position:position + 60]}»")
        totals[FRUIT[pair[2]]] += int(pair[1])
        position = pair.end()
        if position < len(text):
            separator = SEPARATOR.match(text, position)
            if not separator or separator.end() == len(text):
                raise ValueError(f"Ожидался разделитель перед «{text[position:position + 60]}»")
            position = separator.end()
    return Counts(**totals)
