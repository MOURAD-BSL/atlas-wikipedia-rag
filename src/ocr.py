"""Optional, bounded local OCR through the Tesseract executable."""

from __future__ import annotations

import shutil
import subprocess
import threading
from typing import Any

from . import config
from .document_processing import CapabilityUnavailable, DocumentProcessingError

_TESSERACT_LOCK = threading.RLock()


class TesseractOCR:
    """Use the separately installed Tesseract engine with explicit time limits."""

    def __init__(self, languages: str | None = None, executable: str | None = None) -> None:
        self.languages = languages or config.ATLAS_OCR_LANGUAGES
        self.executable = executable if executable is not None else config.ATLAS_TESSERACT_CMD
        self._pytesseract: Any | None = None
        self._resolved_executable: str | None = None

    def ensure_available(self) -> None:
        """Fail with setup guidance before expensive image rendering starts."""
        if self._pytesseract is not None and self._resolved_executable is not None:
            return
        try:
            import pytesseract
        except ImportError as error:
            raise CapabilityUnavailable(
                "OCR needs the pytesseract Python package. Install ATLAS requirements and retry."
            ) from error

        candidate = self.executable or shutil.which("tesseract")
        if not candidate:
            raise CapabilityUnavailable(
                "OCR needs the Tesseract executable. Install Tesseract OCR, then set ATLAS_TESSERACT_CMD "
                "in .env to its executable path or add it to PATH."
            )
        resolved = shutil.which(candidate) or candidate
        try:
            result = subprocess.run(
                [resolved, "--version"], capture_output=True, text=True, timeout=3, check=False, shell=False,
            )
        except (OSError, subprocess.TimeoutExpired) as error:
            raise CapabilityUnavailable(
                "Atlas could not start Tesseract. Check ATLAS_TESSERACT_CMD in .env and restart Atlas."
            ) from error
        if result.returncode != 0:
            raise CapabilityUnavailable(
                "Atlas could not verify Tesseract. Check ATLAS_TESSERACT_CMD in .env and restart Atlas."
            )
        self._pytesseract = pytesseract
        self._resolved_executable = resolved

    def recognize(self, image: Any, timeout_seconds: float | None = None) -> str:
        """Return recognized text, with per-call timeout and no document logging."""
        self.ensure_available()
        timeout = timeout_seconds or config.ATLAS_OCR_PAGE_TIMEOUT_SECONDS
        try:
            with _TESSERACT_LOCK:
                self._pytesseract.pytesseract.tesseract_cmd = self._resolved_executable
                text = self._pytesseract.image_to_string(image, lang=self.languages, timeout=timeout)
        except RuntimeError as error:
            if "timeout" in str(error).casefold() or "timed out" in str(error).casefold():
                raise DocumentProcessingError("OCR exceeded its time limit. Use a clearer or smaller image.") from error
            raise DocumentProcessingError("Tesseract could not recognize this image.") from error
        except Exception as error:
            raise DocumentProcessingError("Tesseract could not recognize this image. Check the configured OCR languages.") from error
        return text.strip()
