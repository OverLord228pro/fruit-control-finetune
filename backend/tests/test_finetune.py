"""Проверяет ID весов, фоновые TXT и приоритет проверочных кадров."""

from pathlib import Path

from PIL import Image, ImageDraw

from backend.app.detector import load_model, weights_path
from ml.data_labels import class_names
from ml.data_manifest import label_for
from ml.data_records import Frame
from ml.finetune_open_images import tagged
from ml.prepare_finetune import assemble, write_labels


ROOT = Path(__file__).resolve().parents[2]


def test_class_order_matches_training_yaml():
    yaml = ROOT / "docs/training_log/public_train/dataset.yaml"
    expected = {0: "apple", 1: "banana", 2: "pear", 3: "orange"}
    assert class_names(yaml) == expected
    assert load_model(ROOT / "weights/stage1.pt").names == expected
    assert load_model(weights_path()).names == expected


def test_lemon_background_has_empty_yolo_file(tmp_path):
    boxes, kind = tagged([("Lemon", "0.1", "0.9", "0.2", "0.8")])
    label = tmp_path / "labels" / "negative.txt"
    write_labels(label, boxes)
    assert kind == "lemon" and label.read_bytes() == b""


def test_training_drops_mirror_of_hard_val(tmp_path):
    path = tmp_path / "sources"
    path.mkdir()
    photo = Image.new("RGB", (84, 64), "white")
    sketch = ImageDraw.Draw(photo)
    sketch.ellipse((4, 8, 41, 32), fill="red")
    sketch.rectangle((38, 29, 68, 51), fill="black")
    train, hard = path / "train.jpg", path / "hard.jpg"
    photo.save(train)
    photo.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(hard)
    base = [dict(file="sources/train.jpg", source="first", license="test", subset="train",
                 classes="", boxes="0", negative_kind="lemon")]
    frames = [Frame(hard, [], "second", "test", "val_hard", negative_kind="lemon")]
    rows, leaks = assemble(tmp_path, base, [], frames)
    assert [row["subset"] for row in rows] == ["val_hard"]
    assert label_for(tmp_path / rows[0]["file"]).read_bytes() == b""
    assert len(leaks) == 1 and leaks[0]["subset"] == "train"
