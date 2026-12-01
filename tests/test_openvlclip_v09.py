from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image

from vision_language_benchmarks.adapters import openvlclip_v09
from vision_language_benchmarks.prompts import (
    CLIP_BENCHMARK_CIFAR_TEMPLATES,
    classification_prompt_groups,
    model_input_policy,
)
from vision_language_benchmarks.registry import get_model


class FakeDevice:
    def __init__(self, value: str) -> None:
        self.type = value.split(":", maxsplit=1)[0]

    def __str__(self) -> str:
        return self.type


class FakeTensor:
    def __init__(self, values: np.ndarray) -> None:
        self.values = values

    def detach(self) -> FakeTensor:
        return self

    def float(self) -> FakeTensor:
        return self

    def cpu(self) -> FakeTensor:
        return self

    def numpy(self) -> np.ndarray:
        return self.values


class FakeImageProcessor:
    transform = "keep_ratio"
    size = 448
    use_cv2_resize = True


class FakeTokenizer:
    vocab_size = 131_072
    model_max_length = 8_192
    padding_side = "right"


class FakePreprocess:
    def __call__(self, image: Image.Image) -> tuple[int, tuple[int, int]]:
        return image.getpixel((0, 0))[0], image.size


class FakeModel:
    def __init__(self, model_id: str, revision: str) -> None:
        self.embedding_space_metadata = SimpleNamespace(
            model_id=model_id,
            model_revision=revision,
            preprocessing_id="clipstral-keep-ratio-test",
            embedding_strategy="native_global",
            normalization="l2",
        )
        self.image_processor = FakeImageProcessor()
        self.tokenizer = FakeTokenizer()
        self.image_batches: list[list[tuple[int, tuple[int, int]]]] = []
        self.text_batches: list[tuple[str, ...]] = []
        self.image_normalize_values: list[bool] = []
        self.text_normalize_values: list[bool] = []
        self.evaluated = False

    def validate_embedding_dimension(self, value: object | None, *, name: str) -> int:
        del name
        return 1024 if value is None else int(value)

    def to(self, device: object) -> FakeModel:
        del device
        return self

    def eval(self) -> FakeModel:
        self.evaluated = True
        return self

    def parameters(self) -> list[SimpleNamespace]:
        return [SimpleNamespace(numel=lambda: 17)]

    def encode_image(
        self,
        images: list[tuple[int, tuple[int, int]]],
        *,
        normalize: bool,
    ) -> FakeTensor:
        self.image_batches.append(list(images))
        self.image_normalize_values.append(normalize)
        values = np.zeros((len(images), 1024), dtype=np.float32)
        for index, (red, (width, height)) in enumerate(images):
            values[index, :3] = (red, width, height)
        return FakeTensor(values)

    def encode_texts(
        self,
        texts: tuple[str, ...],
        *,
        normalize: bool,
    ) -> FakeTensor:
        self.text_batches.append(tuple(texts))
        self.text_normalize_values.append(normalize)
        values = np.zeros((len(texts), 1024), dtype=np.float32)
        for index, text in enumerate(texts):
            values[index, :2] = (ord(text[0]), len(text))
        return FakeTensor(values)


def test_clipstral_spec_and_prompt_protocols_are_pinned() -> None:
    spec = get_model("openvlclip_clipstral")

    assert spec.adapter == "openvlclip_v09"
    assert spec.dependency_extra == "openvlclip09"
    assert spec.model_id == "mistralai/Mistral-Multimodal-Embed-1B"
    assert spec.checkpoint_revision == "4d0e936674cff0439f1727058fcf98fc15066090"
    assert spec.repository_revision == "dbcf10a560f4d33c9fe4012b1ee2772504aee147"
    assert spec.checkpoint_filename == "model.safetensors"
    assert spec.checkpoint_size_bytes == 2_483_290_508
    assert spec.global_embedding_dimension == 1024
    assert spec.experimental_languages == ("ja",)
    assert spec.weight_license_status == "verified"

    p0, p0_policy, _ = classification_prompt_groups(["cat"], "p0", spec.key)
    p1, p1_policy, _ = classification_prompt_groups(["cat"], "p1", spec.key)

    assert p0[0][0] == CLIP_BENCHMARK_CIFAR_TEMPLATES[0].format(c="cat")
    assert len(p0[0]) == len(CLIP_BENCHMARK_CIFAR_TEMPLATES)
    assert p0_policy == "clip_benchmark_zeroshot_templates"
    assert p1 == [["a photo of a cat."]]
    assert p1_policy == "clipstral_single_photo_template"
    assert model_input_policy(spec.key, "classification", "p1") is None
    assert model_input_policy(spec.key, "retrieval", "p2") is None


def test_clipstral_adapter_uses_official_api_and_preserves_input_order(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    spec = get_model("openvlclip_clipstral")
    snapshot = tmp_path / "snapshot"
    snapshot.mkdir()
    (snapshot / "model.safetensors").write_bytes(b"test checkpoint")
    cache_dir = tmp_path / "hf-cache"
    preprocess = FakePreprocess()
    model = FakeModel(spec.model_id, spec.checkpoint_revision or "")
    factory_calls: list[dict[str, Any]] = []

    def create_model_and_transforms(**kwargs: Any) -> tuple[FakeModel, None, FakePreprocess]:
        factory_calls.append(kwargs)
        return model, None, preprocess

    fake_openvlclip = SimpleNamespace(
        create_model_and_transforms=create_model_and_transforms,
    )

    def fake_import_module(name: str) -> object:
        assert name == "openvlclip"
        return fake_openvlclip

    def fake_package_version(name: str) -> str:
        versions = {
            "openvlclip": "0.9.0",
            "transformers": "5.20.1",
            "opencv-python-headless": "4.12.0.88",
        }
        return versions[name]

    def initialize_adapter(
        adapter: Any,
        model_spec: Any,
        device: str,
        precision: str,
    ) -> None:
        adapter.spec = model_spec
        adapter.device = device
        adapter.precision = precision
        adapter.device_object = FakeDevice(device)
        adapter.torch = SimpleNamespace(inference_mode=nullcontext)

    monkeypatch.setattr(
        openvlclip_v09,
        "importlib",
        SimpleNamespace(import_module=fake_import_module),
    )
    monkeypatch.setattr(openvlclip_v09, "package_version", fake_package_version)
    monkeypatch.setattr(openvlclip_v09, "configure_huggingface_cache", lambda: cache_dir)
    monkeypatch.setattr(
        openvlclip_v09,
        "download_huggingface_snapshot",
        lambda repository, revision, *, cache_dir: snapshot,
    )
    monkeypatch.setattr(openvlclip_v09.TorchAdapter, "__init__", initialize_adapter)

    adapter = openvlclip_v09.Adapter(spec, "cpu", "fp32")
    images = [
        Image.new("RGB", (28, 56), (1, 2, 3)),
        Image.new("RGB", (56, 28), (4, 5, 6)),
    ]
    image_batch = adapter.preprocess_images(images)
    image_features = adapter.encode_images(image_batch)
    texts = adapter.preprocess_texts(
        ["cat", "a longer caption"],
        "retrieval",
        "en",
    )
    text_features = adapter.encode_texts(texts, "retrieval", "en")
    metadata = adapter.metadata()

    assert factory_calls == [
        {
            "model_name": "clipstral",
            "pretrained": "official",
            "precision": "fp32",
            "device": "cpu",
            "cache_dir": str(cache_dir),
            "logit_scale_mode": "cosine",
        }
    ]
    assert model.evaluated
    assert model.image_batches == [[(1, (28, 56)), (4, (56, 28))]]
    assert model.image_normalize_values == [False]
    assert image_features.shape == (2, 1024)
    assert image_features[:, :3].tolist() == [[1.0, 28.0, 56.0], [4.0, 56.0, 28.0]]
    assert texts == ("cat", "a longer caption")
    assert model.text_batches == [texts]
    assert model.text_normalize_values == [False]
    assert text_features.shape == (2, 1024)
    assert text_features[:, :2].tolist() == [
        [float(ord("c")), 3.0],
        [float(ord("a")), 16.0],
    ]
    assert np.isfinite(image_features).all()
    assert np.isfinite(text_features).all()
    assert metadata["implementation_version"] == "0.9.0"
    assert metadata["model_library_source_revision"] == spec.repository_revision
    assert metadata["global_embedding_dimension"] == 1024
    assert metadata["preprocessing_config"]["image_processor"]["transform"] == "keep_ratio"
    assert metadata["supports_variable_resolution"] is True
    assert metadata["supports_instructions"] is False
