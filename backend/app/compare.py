"""Сверяет рабочие счётчики с накладной по четырём классам.
Сомнительные рамки сопровождаются отдельной подсказкой о пересъёмке.
"""

from collections import Counter

from backend.app.schemas import Comparison, Counts, Detection
from ml.data_records import CLASS_NAMES

MATCH = "совпадает"
LESS = "меньше ожидаемого - проверьте"
MORE = "больше ожидаемого - проверьте"
RETAKE = "есть сомнительные рамки - переснимите"


def compare(expected: Counts, detection: Detection) -> list[Comparison]:
    uncertain = Counter(box.class_name for box in detection.boxes if box.uncertain)
    result = []
    for name in CLASS_NAMES:
        want, found = getattr(expected, name), getattr(detection.counts, name)
        if found < want:
            status = LESS
        elif found > want:
            status = MORE
        else:
            status = RETAKE if uncertain[name] else MATCH
        result.append(Comparison(class_name=name, expected=want, found=found, status=status,
                                 uncertain=uncertain[name]))
    return result
