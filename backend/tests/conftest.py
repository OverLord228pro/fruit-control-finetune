"""Фикстуры маленького фото и заранее известного результата.
В тестах API инференс модели подменён этим результатом.
"""

from io import BytesIO

import pytest
from PIL import Image

from backend.app.schemas import Box, Counts, Detection


@pytest.fixture
def photo() -> bytes:
    output = BytesIO()
    Image.new("RGB", (40, 30), "white").save(output, "PNG")
    return output.getvalue()


@pytest.fixture
def detection() -> Detection:
    return Detection(width=40, height=30, counts=Counts(apple=1), boxes=[
        Box(class_id=0, class_name="apple", confidence=0.8, box=(1, 2, 20, 15), uncertain=False),
        Box(class_id=2, class_name="pear", confidence=0.2, box=(5, 6, 25, 16), uncertain=True),
    ])
