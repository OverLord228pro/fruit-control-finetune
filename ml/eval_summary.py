"""Строит метрики для одного набора и подбирает порог по Macro F1.
Для mAP используется сетка IoU 0.50–0.95 с шагом 0.05.
"""

from ml.data_records import CLASS_NAMES
from ml.metrics import Observation, average_precision, count_errors, matches, mean, prf

IOU_GRID = [round(0.5 + 0.05 * i, 2) for i in range(10)]


def scores_at(matches_by_class: list, confidence: float) -> dict:
    by_class = {}
    for name, (total, hits) in zip(CLASS_NAMES, matches_by_class):
        working = [hit for score, hit in hits if score >= confidence]
        tp = sum(working)
        precision, recall, f1 = prf(tp, len(working) - tp, total - tp)
        by_class[name] = dict(boxes=total, tp=tp, fp=len(working) - tp, fn=total - tp,
                              precision=precision, recall=recall, f1=f1)
    return by_class


def best_threshold(frames: list[Observation]) -> tuple[float, dict]:
    cached = [matches(frames, cls, 0.50) for cls in range(4)]
    scores = {}
    for i in range(1, 10):
        threshold = round(i / 10, 1)
        scores[threshold] = mean([value["f1"] for value in scores_at(cached, threshold).values()])
    winner = max(scores, key=lambda threshold: (scores[threshold], threshold))
    return winner, scores


def summarize(frames: list[Observation], confidence: float) -> dict:
    grid = [[matches(frames, cls, threshold) for cls in range(4)] for threshold in IOU_GRID]
    by_class = scores_at(grid[0], confidence)
    averages = []
    for batch in grid:
        values = [average_precision(total, hits) for total, hits in batch]
        averages.append(mean([value for value in values if value is not None]))
    lemons = [frame for frame in frames if all(cls != 3 for cls, _ in frame.truth)
              and any(kind in frame.negative_kind for kind in ("lemon", "mandarin", "clementine", "lime"))]
    false_oranges = sum(any(cls == 3 and score >= confidence for cls, score, _ in frame.predicted)
                        for frame in lemons)
    errors = count_errors(frames, confidence)
    exact = sum(not any(values) for values in errors)
    return dict(images=len(frames), empty_images=sum(not frame.truth for frame in frames),
                by_class=by_class, macro_f1=mean([item["f1"] for item in by_class.values()]),
                map50=averages[0], map50_95=mean(averages),
                count_mae=mean([error for values in errors for error in values]),
                exact_counts=exact, exact_count_fraction=exact / len(frames) if frames else 0,
                citrus_test=dict(images=len(lemons), false_oranges=false_oranges,
                                 fraction=false_oranges / len(lemons) if lemons else None))
