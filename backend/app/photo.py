"""Проверяет загружаемые JPEG/PNG и читает их с учётом EXIF.
Общий декодер используется при распознавании и сохранении.
"""

from io import BytesIO

from fastapi import HTTPException, UploadFile
from PIL import Image, ImageOps

MAX_BYTES = 16 * 1024 * 1024
MAX_PIXELS = 25_000_000


def decode_photo(content: bytes) -> tuple[Image.Image, str]:
    if len(content) > MAX_BYTES:
        raise HTTPException(413, "Фото должно весить до 16 МБ")
    try:
        with Image.open(BytesIO(content)) as original:
            if original.format not in {"JPEG", "PNG"}:
                raise HTTPException(415, "Поддерживаются только JPEG и PNG")
            if original.width * original.height > MAX_PIXELS:
                raise HTTPException(413, "Фото должно содержать до 25 мегапикселей")
            extension = ".jpg" if original.format == "JPEG" else ".png"
            image = ImageOps.exif_transpose(original).convert("RGB")
    except Image.DecompressionBombError as error:
        raise HTTPException(413, "Слишком большое разрешение фото") from error
    except (OSError, ValueError, SyntaxError) as error:
        raise HTTPException(400, "Не удалось открыть фото. Проверьте JPEG или PNG") from error
    return image, extension


def read_photo(upload: UploadFile) -> tuple[bytes, Image.Image, str]:
    content = upload.file.read(MAX_BYTES + 1)
    image, extension = decode_photo(content)
    return content, image, extension
