from io import BytesIO
from types import SimpleNamespace

import pytest

from PIL import Image

from src.document_processing import DocumentProcessingError
from src.multimodal import GeminiVisionAnalyzer, MultimodalCapabilityUnavailable, MultimodalError


def _png_bytes():
    buffer = BytesIO()
    Image.new("RGB", (32, 20), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_gemini_vision_uses_real_image_input_and_returns_model_trace():
    class FakeModels:
        def __init__(self):
            self.arguments = None

        def generate_content(self, **kwargs):
            self.arguments = kwargs
            return SimpleNamespace(text="A diagram with an input layer and two hidden layers.")

    models = FakeModels()
    analyzer = GeminiVisionAnalyzer(
        api_key="test-key", model="test-vision-model", client=SimpleNamespace(models=models),
    )

    result = analyzer.analyze("diagram.png", _png_bytes(), "Describe the architecture.")

    assert "USER REQUEST" in models.arguments["contents"][0]
    assert "Describe the architecture" in models.arguments["contents"][0]
    image_part = models.arguments["contents"][1]
    assert image_part.inline_data.mime_type == "image/jpeg"
    assert image_part.inline_data.data
    assert result.text.startswith("A diagram")
    assert result.model_used == "test-vision-model"
    assert result.latency_ms >= 0


def test_gemini_vision_requires_key_and_rejects_invalid_questions_or_images():
    with pytest.raises(MultimodalCapabilityUnavailable, match="GEMINI_API_KEY"):
        GeminiVisionAnalyzer(api_key="")

    analyzer = GeminiVisionAnalyzer(api_key="test-key", client=SimpleNamespace(models=None))
    with pytest.raises(DocumentProcessingError, match="Enter a question"):
        analyzer.analyze("diagram.png", _png_bytes(), " ")
    with pytest.raises(DocumentProcessingError, match="could not decode"):
        analyzer.analyze("diagram.png", b"not an image", "Describe it")


def test_gemini_vision_reports_provider_errors_without_exposing_request_data():
    class FailingModels:
        def generate_content(self, **kwargs):
            raise RuntimeError("private provider response details")

    analyzer = GeminiVisionAnalyzer(
        api_key="test-key", model="test-model", client=SimpleNamespace(models=FailingModels()),
    )
    with pytest.raises(MultimodalError, match="test-model") as error:
        analyzer.analyze("diagram.png", _png_bytes(), "Describe it")
    assert "private provider response details" not in str(error.value)
