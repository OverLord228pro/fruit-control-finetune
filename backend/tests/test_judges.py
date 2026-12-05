import pytest

from ml.score_judges import judge_boxes, judge_pairs


def test_judges_match_relative_names_and_keep_empty_labels(tmp_path):
    images = tmp_path / "images"
    labels = tmp_path / "labels"
    (images / "part").mkdir(parents=True)
    (labels / "part").mkdir(parents=True)
    image = images / "part/frame.jpeg"
    image.touch()

    with pytest.raises(ValueError, match="Нет TXT"):
        judge_pairs(images, labels)

    label = labels / "part/frame.txt"
    label.touch()
    assert judge_pairs(images, labels) == [(image, label)]
    assert judge_boxes(label, {0: 0}, 0) == []


def test_judges_remap_ids_and_reject_bad_coordinates(tmp_path):
    label = tmp_path / "frame.txt"
    label.write_text("1 0.5 0.5 0.5 0.5\n", encoding="utf-8")
    assert judge_boxes(label, {0: 2}, 1) == [(2, (0.25, 0.25, 0.75, 0.75))]
    label.write_text("1 0.5 0.5 -0.5 0.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="строка 1"):
        judge_boxes(label, {0: 2}, 1)
