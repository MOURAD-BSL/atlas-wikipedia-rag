"""Safe image decoding shared by OCR ingestion and multimodal providers."""

from __future__ import annotations

import io
import warnings
from pathlib import Path
from typing import Any

from . import config
from .document_processing import CapabilityUnavailable, DocumentProcessingError

IMAGE_FORMATS = {
    ".png": ("PNG", "image/png"),
    ".jpg": ("JPEG", "image/jpeg"),
    ".jpeg": ("JPEG", "image/jpeg"),
    ".webp": ("WEBP", "image/webp"),
    ".bmp": ("BMP", "image/bmp"),
    ".tif": ("TIFF", "image/tiff"),
    ".tiff": ("TIFF", "image/tiff"),
}


def decode_image(payload: bytes, filename: str) -> tuple[Any, str]:
    """Decode a supported image after checking its real format and pixel dimensions."""
    expected = IMAGE_FORMATS.get(Path(filename).suffix.casefold())
    if expected is None:
        raise DocumentProcessingError("Use a PNG, JPEG, WEBP, BMP, or TIFF image.")
    try:
        from PIL import Image, ImageOps
    except ImportError as error:  # pragma: no cover - requirements include Pillow
        raise CapabilityUnavailable("Image support requires Pillow. Install the project requirements and retry.") from error

    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(payload)) as probe:
                if probe.format != expected[0]:
                    raise DocumentProcessingError("The image extension does not match its actual file format.")
                if getattr(probe, "n_frames", 1) != 1:
                    raise DocumentProcessingError("Multi-frame images are not supported. Export one frame and retry.")
                width, height = probe.size
                if width < 1 or height < 1 or width * height > config.ATLAS_IMAGE_MAX_PIXELS:
                    raise DocumentProcessingError(
                        f"Images are limited to {config.ATLAS_IMAGE_MAX_PIXELS:,} pixels. Resize this image and retry."
                    )
                probe.verify()
            with Image.open(io.BytesIO(payload)) as source:
                image = ImageOps.exif_transpose(source)
                image.load()
                return image.copy(), expected[1]
    except DocumentProcessingError:
        raise
    except (Image.DecompressionBombError, Image.DecompressionBombWarning) as error:
        raise DocumentProcessingError("The image dimensions are too large to process safely.") from error
    except Exception as error:
        raise DocumentProcessingError("Atlas could not decode this image. Check that the file is complete and valid.") from error


def encode_gemini_image(image: Any) -> tuple[bytes, str]:
    """Normalize a validated image to bounded JPEG bytes accepted by Gemini."""
    try:
        normalized = image.convert("RGB")
        output = io.BytesIO()
        normalized.save(output, format="JPEG", quality=90, optimize=True)
        data = output.getvalue()
    except Exception as error:
        raise DocumentProcessingError("Atlas could not prepare this image for Gemini Vision.") from error
    if len(data) > config.MAX_UPLOAD_BYTES:
        raise DocumentProcessingError("The prepared image exceeds the configured upload limit.")
    return data, "image/jpeg"
