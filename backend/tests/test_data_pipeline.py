"""Проверяет утечку между train и val, даже после перекодирования.
Дополнительно проверяет, что групповая рамка исключает весь кадр.
"""

from PIL import Image, ImageDraw

from ml.build_val import overlaps
from ml.data_dedup import deduplicate
from ml.data_records import Frame
from ml.open_images import read_candidates


def test_duplicate_goes_to_val(tmp_path):
    image = Image.new("RGB", (72, 64), "white")
    draw = ImageDraw.Draw(image)
    draw.ellipse((4, 8, 41, 32), fill="red")
    draw.rectangle((38, 29, 68, 51), fill="black")
    train, val = tmp_path / "train.jpg", tmp_path / "val.png"
    image.save(train)
    image.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(val)
    rows = [{"file": train.name}], [{"file": val.name}]
    assert overlaps(tmp_path, *rows) == [("train.jpg", "val.png")]
    frames = [Frame(train, [], "a", "", "train"), Frame(val, [], "b", "", "val_oi")]
    kept, log = deduplicate(frames)
    assert kept == [frames[1]]
    assert log[0]["subset"] == "train" and log[0]["matched_subset"] == "val_oi"


def test_exclude_group_depiction_and_distractors(tmp_path):
    classes = tmp_path / "classes.csv"
    classes.write_text("a,Apple\nb,Banana\np,Pear\no,Orange\nl,Lemon\n")
    labels = tmp_path / "labels.csv"
    labels.write_text("ImageID,Source,LabelName,Confidence,XMin,XMax,YMin,YMax,"
                      "IsOccluded,IsTruncated,IsGroupOf,IsDepiction,IsInside\n"
                      "bad,x,a,1,0,1,0,1,0,0,1,0,0\n"
                      "bad,x,p,1,0,1,0,1,0,0,0,0,0\n"
                      "drawn,x,o,1,0,1,0,1,0,0,0,1,0\n"
                      "mixed,x,o,1,0,1,0,1,0,0,0,0,0\n"
                      "mixed,x,l,1,0,1,0,1,0,0,0,0,0\n"
                      "neg,x,l,1,0,1,0,1,0,0,1,0,0\n"
                      "valid,x,b,1,0,1,0,1,0,0,0,0,0\n")
    assert read_candidates(labels, classes, "train") == {
        "neg": ([], "lemon"), "valid": ([("Banana", "0", "0", "1", "1")], ""),
    }
