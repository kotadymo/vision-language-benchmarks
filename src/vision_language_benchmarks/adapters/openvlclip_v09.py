from __future__ import annotations

import importlib
import time
from collections.abc import Sequence
from typing import Any

import numpy as np
from numpy.typing import NDArray
from PIL import Image

from vision_language_benchmarks.adapters.base import (
    TextTask,
    TorchAdapter,
    checkpoint_fingerprint,
    configure_huggingface_cache,
    download_huggingface_snapshot,
    package_version,
    parameter_count,
    tensor_to_numpy,
)
from vision_language_benchmarks.errors import DataIntegrityError
from vision_language_benchmarks.registry import ModelSpec

_MODEL_KEY = "openvlclip_clipstral"
_MODEL_NAME = "clipstral"
_OPENVLCLIP_VERSION = "0.9.0"


class Adapter(TorchAdapter):
    def __init__(self, spec: ModelSpec, device: str, precision: str) -> None:
        super().__init__(spec, device, precision)
        if spec.key != _MODEL_KEY:
            raise ValueError(f"Unsupported OpenVLCLIP v0.9.0 model: {spec.key!r}.")
        if (
            spec.hf_repository is None
            or spec.checkpoint_revision is None
            or spec.checkpoint_filename is None
            or spec.global_embedding_dimension is None
        ):
            raise DataIntegrityError(
                f"Model {spec.key!r} is missing pinned checkpoint metadata."
            )

        self.openvlclip_version = package_version("openvlclip")
        if self.openvlclip_version != _OPENVLCLIP_VERSION:
            raise DataIntegrityError(
                f"Expected openvlclip=={_OPENVLCLIP_VERSION}, "
                f"found {self.openvlclip_version}."
            )
        self.transformers_version = package_version("transformers")
        self.opencv_version = package_version("opencv-python-headless")
        self.cache_dir = configure_huggingface_cache()

        started = time.perf_counter()
        self.snapshot_path = download_huggingface_snapshot(
            spec.hf_repository,
            spec.checkpoint_revision,
            cache_dir=self.cache_dir,
        )
        fingerprint = checkpoint_fingerprint(
            self.snapshot_path,
            filenames=(spec.checkpoint_filename,),
        )
        openvlclip = importlib.import_module("openvlclip")
        self.model, _, self.preprocess = openvlclip.create_model_and_transforms(
            model_name=_MODEL_NAME,
            pretrained=spec.pretrained_tag,
            precision=precision,
            device=str(self.device_object),
            cache_dir=str(self.cache_dir),
            logit_scale_mode="cosine",
        )
        if not callable(self.preprocess):
            raise DataIntegrityError("OpenVLCLIP did not return an image preprocessor.")

        embedding_space = getattr(self.model, "embedding_space_metadata", None)
        if (
            embedding_space is None
            or getattr(embedding_space, "model_id", None) != spec.model_id
            or getattr(embedding_space, "model_revision", None)
            != spec.checkpoint_revision
        ):
            raise DataIntegrityError(
                "OpenVLCLIP returned an embedding space that does not match the "
                "registered checkpoint identity."
            )
        dimension = self.model.validate_embedding_dimension(
            None,
            name="global embedding dimension",
        )
        if dimension != spec.global_embedding_dimension:
            raise DataIntegrityError(
                f"OpenVLCLIP returned {dimension}D features; "
                f"expected {spec.global_embedding_dimension}D."
            )

        self.image_processor = getattr(self.model, "image_processor", None)
        self.tokenizer = getattr(self.model, "tokenizer", None)
        if self.image_processor is None or self.tokenizer is None:
            raise DataIntegrityError(
                "OpenVLCLIP did not expose Clipstral's official image processor "
                "and tokenizer."
            )
        self.preprocessing_identity = getattr(
            embedding_space,
            "preprocessing_id",
            None,
        )
        if not isinstance(self.preprocessing_identity, str) or not self.preprocessing_identity:
            raise DataIntegrityError("OpenVLCLIP did not identify its preprocessing contract.")

        self.model.to(self.device_object).eval()
        self.embedding_space_metadata = embedding_space
        self.embedding_dimension = dimension
        self.model_download_seconds = time.perf_counter() - started
        self.checkpoint_sha256 = fingerprint["checkpoint_sha256"]
        self.checkpoint_files = fingerprint["checkpoint_files"]
        self.model_checkpoint_size_bytes = sum(
            (self.snapshot_path / item["path"]).stat().st_size
            for item in self.checkpoint_files
        )
        self.max_text_length = self._tokenizer_max_length()
        self.preprocessing_config = self._preprocessing_config()

    def _tokenizer_max_length(self) -> int | None:
        value = getattr(self.tokenizer, "model_max_length", None)
        if isinstance(value, int) and not isinstance(value, bool) and 0 < value < 100_000:
            return value
        return None

    def _preprocessing_config(self) -> dict[str, Any]:
        return {
            "openvlclip_model_name": _MODEL_NAME,
            "image_preprocessor_class": type(self.preprocess).__name__,
            "image_processor_class": type(self.image_processor).__name__,
            "image_processor": {
                name: getattr(self.image_processor, name, None)
                for name in ("transform", "size", "use_cv2_resize")
            },
            "tokenizer_class": type(self.tokenizer).__name__,
            "tokenizer": {
                "vocabulary_size": getattr(self.tokenizer, "vocab_size", None),
                "model_max_length": self.max_text_length,
                "padding_side": getattr(self.tokenizer, "padding_side", None),
            },
            "preprocessing_identity": self.preprocessing_identity,
            "image_batching_strategy": "ordered_keep_ratio_tensor_sequence",
            "text_encoding": "official_encode_texts_with_model_owned_tokenizer",
        }

    def preprocess_images(self, images: Sequence[Image.Image]) -> list[Any]:
        if not images:
            raise ValueError("Cannot preprocess an empty image batch.")
        return [self.preprocess(image) for image in images]

    def _validate_features(
        self,
        features: Any,
        expected_count: int,
        modality: str,
    ) -> NDArray[np.float32]:
        values = tensor_to_numpy(features)
        if values.shape != (expected_count, self.embedding_dimension):
            raise DataIntegrityError(
                f"OpenVLCLIP returned {modality} features with shape {values.shape}; "
                f"expected ({expected_count}, {self.embedding_dimension})."
            )
        return values

    def encode_images(self, batch: Any) -> NDArray[np.float32]:
        if not isinstance(batch, Sequence) or isinstance(batch, (str, bytes)) or not batch:
            raise ValueError("Clipstral expects a non-empty sequence of preprocessed images.")
        with self.inference_context():
            features = self.model.encode_image(batch, normalize=False)
        return self._validate_features(features, len(batch), "image")

    def preprocess_texts(
        self,
        texts: Sequence[str],
        task: TextTask,
        language: str,
    ) -> tuple[str, ...]:
        del task, language
        if not texts:
            raise ValueError("Cannot preprocess an empty text batch.")
        if any(not isinstance(text, str) for text in texts):
            raise TypeError("Text inputs must be strings.")
        return tuple(texts)

    def encode_texts(
        self,
        batch: Any,
        task: TextTask,
        language: str,
    ) -> NDArray[np.float32]:
        del task, language
        if not isinstance(batch, Sequence) or isinstance(batch, (str, bytes)) or not batch:
            raise ValueError("Clipstral expects a non-empty sequence of text inputs.")
        if any(not isinstance(text, str) for text in batch):
            raise TypeError("Text inputs must be strings.")
        with self.inference_context():
            features = self.model.encode_texts(batch, normalize=False)
        return self._validate_features(features, len(batch), "text")

    def metadata(self) -> dict[str, Any]:
        return {
            "adapter_name": "openvlclip_v09_clipstral",
            "implementation_version": self.openvlclip_version,
            "model_library": "openvlclip",
            "model_library_source_revision": self.spec.repository_revision,
            "pretrained_tag": self.spec.pretrained_tag,
            "transformers_version": self.transformers_version,
            "opencv_version": self.opencv_version,
            "tokenizer_implementation_version": self.transformers_version,
            "tokenizer_repository": self.spec.tokenizer_repository,
            "tokenizer_revision": self.spec.tokenizer_revision,
            "tokenizer_license": self.spec.tokenizer_license,
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_files": self.checkpoint_files,
            "model_checkpoint_size_bytes": self.model_checkpoint_size_bytes,
            "model_download_seconds": self.model_download_seconds,
            "parameter_count": parameter_count(self.model),
            "global_embedding_dimension": self.embedding_dimension,
            "embedding_strategy": getattr(
                self.embedding_space_metadata,
                "embedding_strategy",
                None,
            ),
            "embedding_normalization": getattr(
                self.embedding_space_metadata,
                "normalization",
                None,
            ),
            "preprocessing_identity": self.preprocessing_identity,
            "preprocessing_config": self.preprocessing_config,
            "max_text_length": self.max_text_length,
            "supports_variable_resolution": True,
            "supports_instructions": False,
            "license": self.spec.license,
            "languages": list(self.spec.languages),
            "experimental_languages": list(self.spec.experimental_languages),
        }
