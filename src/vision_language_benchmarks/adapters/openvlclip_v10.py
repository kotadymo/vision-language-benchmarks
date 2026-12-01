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

_MODEL_KEYS = {
    "openvlclip_granite_vision_r2",
    "openvlclip_granite_vision_r2_maxsim",
}
_MODEL_NAME = "granite-embedding-748m-vision-r2"
_OPENVLCLIP_VERSION = "0.10.0"
_MODEL_REVISION = "7998c8b63ecc66aa266005eff1bba8b920c1b2d5"
_DENSE_DIMENSION = 768
_MULTIVECTOR_DIMENSION = 128


class Adapter(TorchAdapter):
    def __init__(self, spec: ModelSpec, device: str, precision: str) -> None:
        super().__init__(spec, device, precision)
        if spec.key not in _MODEL_KEYS or spec.adapter != "openvlclip_v10":
            raise ValueError(f"Unsupported OpenVLCLIP v0.10.0 model: {spec.key!r}.")
        if (
            spec.hf_repository != "ibm-granite/granite-embedding-748m-vision-r2"
            or spec.checkpoint_revision != _MODEL_REVISION
            or spec.repository_revision is None
        ):
            raise DataIntegrityError(
                f"Model {spec.key!r} is missing the pinned Granite checkpoint metadata."
            )

        self.openvlclip_version = package_version("openvlclip")
        if self.openvlclip_version != _OPENVLCLIP_VERSION:
            raise DataIntegrityError(
                f"Expected openvlclip=={_OPENVLCLIP_VERSION}, "
                f"found {self.openvlclip_version}."
            )
        self.transformers_version = package_version("transformers")
        self.sentence_transformers_version = package_version("sentence-transformers")
        self.cache_dir = configure_huggingface_cache()

        started = time.perf_counter()
        self.snapshot_path = download_huggingface_snapshot(
            spec.hf_repository,
            spec.checkpoint_revision,
            cache_dir=self.cache_dir,
        )
        fingerprint = checkpoint_fingerprint(self.snapshot_path)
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
            raise DataIntegrityError("OpenVLCLIP did not return Granite's image preprocessor.")

        embedding_space = getattr(self.model, "embedding_space_metadata", None)
        if (
            embedding_space is None
            or getattr(embedding_space, "model_id", None) != spec.model_id
            or getattr(embedding_space, "model_revision", None) != _MODEL_REVISION
        ):
            raise DataIntegrityError(
                "OpenVLCLIP returned an embedding space that does not match the "
                "registered Granite checkpoint."
            )
        dimension = self.model.validate_embedding_dimension(None, name="global dimension")
        if dimension != _DENSE_DIMENSION:
            raise DataIntegrityError(
                f"OpenVLCLIP returned a {dimension}D global space; expected 768D."
            )

        self.is_maxsim = spec.key.endswith("_maxsim")
        self.embedding_dimension = (
            _MULTIVECTOR_DIMENSION if self.is_maxsim else _DENSE_DIMENSION
        )
        backend = getattr(self.model, "backend", None)
        similarity = getattr(backend, "similarity", None)
        if self.is_maxsim and not callable(similarity):
            raise DataIntegrityError(
                "OpenVLCLIP did not expose the official MultiVectorEncoder similarity API."
            )
        self.embedding_space_metadata = embedding_space
        self.preprocessing_identity = getattr(embedding_space, "preprocessing_id", None)
        if not isinstance(self.preprocessing_identity, str) or not self.preprocessing_identity:
            raise DataIntegrityError("OpenVLCLIP did not identify Granite preprocessing.")

        self.model.to(self.device_object).eval()
        self.model_download_seconds = time.perf_counter() - started
        self.checkpoint_sha256 = fingerprint["checkpoint_sha256"]
        self.checkpoint_files = fingerprint["checkpoint_files"]
        self.model_checkpoint_size_bytes = sum(
            (self.snapshot_path / item["path"]).stat().st_size
            for item in self.checkpoint_files
        )
        self.preprocessing_config = {
            "openvlclip_model_name": _MODEL_NAME,
            "model_revision": _MODEL_REVISION,
            "preprocess_class": type(self.preprocess).__name__,
            "preprocessing_identity": self.preprocessing_identity,
            "image_input": "PIL RGB page image; OpenVLCLIP NaFlex document path",
            "text_input": "raw English query; OpenVLCLIP encode_texts query path",
            "representation": (
                "128D valid token embeddings with official MaxSim"
                if self.is_maxsim
                else "768D single-vector cosine"
            ),
        }

    def preprocess_images(self, images: Sequence[Image.Image]) -> list[Any]:
        if not images:
            raise ValueError("Cannot preprocess an empty image batch.")
        return [self.preprocess(image) for image in images]

    def preprocess_texts(
        self,
        texts: Sequence[str],
        task: TextTask,
        language: str,
    ) -> tuple[str, ...]:
        del task
        if not texts:
            raise ValueError("Cannot preprocess an empty text batch.")
        if language != "en":
            raise ValueError("Granite ViDoRe evaluation is restricted to English queries.")
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Granite query inputs must be non-empty strings.")
        return tuple(texts)

    def _validate_features(
        self,
        features: Any,
        expected_count: int,
        dimension: int,
        modality: str,
    ) -> NDArray[np.float32]:
        values = tensor_to_numpy(features)
        if values.shape != (expected_count, dimension):
            raise DataIntegrityError(
                f"OpenVLCLIP returned {modality} features with shape {values.shape}; "
                f"expected ({expected_count}, {dimension})."
            )
        return values

    def encode_images(self, batch: Any) -> NDArray[np.float32]:
        if not isinstance(batch, Sequence) or isinstance(batch, (str, bytes)) or not batch:
            raise ValueError("Granite expects a non-empty sequence of preprocessed page images.")
        with self.inference_context():
            features = self.model.encode_image(batch, normalize=False)
        return self._validate_features(
            features,
            len(batch),
            _DENSE_DIMENSION,
            "page",
        )

    def encode_texts(
        self,
        batch: Any,
        task: TextTask,
        language: str,
    ) -> NDArray[np.float32]:
        del task
        if not isinstance(batch, Sequence) or isinstance(batch, (str, bytes)) or not batch:
            raise ValueError("Granite expects a non-empty sequence of text queries.")
        if language != "en":
            raise ValueError("Granite ViDoRe evaluation is restricted to English queries.")
        with self.inference_context():
            features = self.model.encode_texts(batch, normalize=False)
        return self._validate_features(
            features,
            len(batch),
            _DENSE_DIMENSION,
            "query",
        )

    def _encode_multivectors(self, features: Any, expected_count: int) -> list[NDArray[np.float32]]:
        if not isinstance(features, Sequence) or len(features) != expected_count:
            raise DataIntegrityError(
                f"OpenVLCLIP returned an invalid number of {self.embedding_dimension}D "
                "multi-vector sequences."
            )
        arrays = []
        for index, item in enumerate(features):
            if not hasattr(item, "detach"):
                raise DataIntegrityError(
                    f"Granite multi-vector item {index} is not a tensor."
                )
            values = item.detach().float().cpu().numpy()
            if (
                values.ndim != 2
                or values.shape[0] == 0
                or values.shape[1] != _MULTIVECTOR_DIMENSION
                or not np.isfinite(values).all()
            ):
                raise DataIntegrityError(
                    f"Granite multi-vector item {index} must be finite [T,128] features."
                )
            arrays.append(np.asarray(values, dtype=np.float32))
        return arrays

    def encode_image_multivectors(self, batch: Any) -> list[NDArray[np.float32]]:
        if not self.is_maxsim:
            raise ValueError("Multi-vector encoding is available only for the MaxSim model key.")
        if not isinstance(batch, Sequence) or isinstance(batch, (str, bytes)) or not batch:
            raise ValueError("Granite expects a non-empty sequence of page images.")
        with self.inference_context():
            features = self.model.encode_document_multivectors(batch)
        return self._encode_multivectors(features, len(batch))

    def encode_query_multivectors(self, batch: Any) -> list[NDArray[np.float32]]:
        if not self.is_maxsim:
            raise ValueError("Multi-vector encoding is available only for the MaxSim model key.")
        if not isinstance(batch, Sequence) or isinstance(batch, (str, bytes)) or not batch:
            raise ValueError("Granite expects a non-empty sequence of text queries.")
        with self.inference_context():
            features = self.model.encode_query_multivectors(batch)
        return self._encode_multivectors(features, len(batch))

    def similarity_multivectors(
        self,
        queries: Sequence[NDArray[np.float32]],
        documents: Sequence[NDArray[np.float32]],
    ) -> NDArray[np.float32]:
        if not self.is_maxsim:
            raise ValueError("MaxSim similarity is available only for the MaxSim model key.")
        if not queries or not documents:
            raise ValueError("MaxSim requires non-empty query and document batches.")
        backend = getattr(self.model, "backend", None)
        similarity = getattr(backend, "similarity", None)
        if not callable(similarity):
            raise DataIntegrityError("Granite MultiVectorEncoder similarity is unavailable.")
        query_tensors = [
            self.torch.from_numpy(np.asarray(item, dtype=np.float32)).to(self.device_object)
            for item in queries
        ]
        document_tensors = [
            self.torch.from_numpy(np.asarray(item, dtype=np.float32)).to(self.device_object)
            for item in documents
        ]
        with self.inference_context():
            scores = similarity(query_tensors, document_tensors)
        values = tensor_to_numpy(scores)
        if values.shape != (len(queries), len(documents)):
            raise DataIntegrityError(
                f"Granite MaxSim returned {values.shape}; expected "
                f"({len(queries)}, {len(documents)})."
            )
        return values

    def metadata(self) -> dict[str, Any]:
        return {
            "adapter_name": "openvlclip_v10_granite_vision_r2",
            "implementation_version": self.openvlclip_version,
            "model_library": "openvlclip",
            "model_library_source_revision": self.spec.repository_revision,
            "model_library_version": self.openvlclip_version,
            "transformers_version": self.transformers_version,
            "sentence_transformers_version": self.sentence_transformers_version,
            "tokenizer_implementation_version": self.transformers_version,
            "tokenizer_repository": self.spec.tokenizer_repository,
            "tokenizer_revision": self.spec.tokenizer_revision,
            "tokenizer_license": self.spec.tokenizer_license,
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_files": self.checkpoint_files,
            "model_checkpoint_size_bytes": self.model_checkpoint_size_bytes,
            "model_download_seconds": self.model_download_seconds,
            "parameter_count": parameter_count(self.model),
            "global_embedding_dimension": (
                _DENSE_DIMENSION if not self.is_maxsim else None
            ),
            "token_embedding_dimension": _MULTIVECTOR_DIMENSION if self.is_maxsim else None,
            "embedding_representation": (
                "multi_vector_maxsim" if self.is_maxsim else "single_vector"
            ),
            "retrieval_head": "maxsim" if self.is_maxsim else "dense_cosine",
            "embedding_strategy": getattr(
                self.embedding_space_metadata,
                "embedding_strategy",
                None,
            ),
            "preprocessing_identity": self.preprocessing_identity,
            "preprocessing_config": self.preprocessing_config,
            "supports_variable_resolution": True,
            "supports_instructions": False,
            "license": self.spec.license,
            "languages": list(self.spec.languages),
        }
