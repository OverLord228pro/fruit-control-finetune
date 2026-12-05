import json

import pytest
from PIL import Image

from ml.judge_coco import coco_truth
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


def test_judges_coco_maps_named_category_and_preserves_background(tmp_path):
    images = tmp_path / "images"
    images.mkdir()
    files = [images / name for name in ("fruit.png", "negative.png")]
    for path in files:
        Image.new("RGB", (20, 10)).save(path)
    labels = tmp_path / "annotations.json"
    data = {
        "images": [{"id": index, "file_name": path.name, "width": 20, "height": 10}
                   for index, path in enumerate(files)],
        "categories": [{"id": 42, "name": "Pear"}],
        "annotations": [{"id": 1, "image_id": 0, "category_id": 42, "bbox": [5, 1, 10, 5]}],
    }
    labels.write_text(json.dumps(data), encoding="utf-8")
    assert coco_truth(images, labels) == [(files[0], [(2, (0.25, 0.1, 0.75, 0.6))]), (files[1], [])]
