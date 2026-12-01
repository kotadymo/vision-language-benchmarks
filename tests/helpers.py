from __future__ import annotations

from typing import Any

from vision_language_benchmarks.embedding_dimensions import (
    EMBEDDING_DIMENSION_STRATEGY,
    NATIVE_EMBEDDING_DIMENSION,
)
from vision_language_benchmarks.evaluation.runner import _make_result
from vision_language_benchmarks.registry import (
    RetrievalVariant,
    get_dataset,
    get_model,
)


def make_result(
    *,
    model_key: str = "openai_clip_b32",
    dataset_key: str = "cifar10",
    language: str = "en",
    protocol: str = "p0",
    status: str = "completed",
    run_id: str | None = None,
    data_terms_confirmed: bool | None = None,
    image_id_order_hash: str = "a" * 64,
    retrieval_variant: RetrievalVariant | None = None,
    embedding_dimension: int | None = None,
    model_metadata_overrides: dict[str, Any] | None = None,
    evaluation_metadata_overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    model = get_model(model_key)
    dataset = get_dataset(dataset_key)
    if retrieval_variant is not None and (
        dataset_key != "crossmodal3600" or dataset.task != "retrieval"
    ):
        raise ValueError("Test retrieval variants are supported only for XM3600.")
    selected_run_id = run_id or f"synthetic-{dataset_key}-{language}-{status}"
    selected_terms_confirmation = (
        dataset.license_status == "requires_user_confirmation" and status == "completed"
        if data_terms_confirmed is None
        else data_terms_confirmed
    )
    if status != "completed":
        metrics = None
        reason = "Synthetic unsuccessful result."
    elif dataset.task == "classification":
        metrics = {"acc1": 0.5, "acc5": 0.9}
        reason = None
    else:
        metrics = {
            "image_retrieval_recall@1": 0.5,
            "image_retrieval_recall@5": 0.7,
            "image_retrieval_recall@10": 0.9,
            "text_retrieval_recall@1": 0.4,
            "text_retrieval_recall@5": 0.6,
            "text_retrieval_recall@10": 0.8,
        }
        reason = None

    image_count = dataset.expected_images or 2
    if dataset.task == "classification":
        class_count = dataset.expected_classes or 2
        text_count = class_count * 18
    else:
        class_count = None
        text_count = (
            dataset.expected_text_count(language, retrieval_variant) or image_count
        )
    dataset_record = {
        "version": "synthetic-v1",
        "dataset_checksum": "b" * 64,
        "actual_sample_count": image_count,
        "text_count": text_count,
        "class_count": class_count,
        "data_integrity_status": "verified",
        "annotation_source": "synthetic test fixture",
    }
    evaluation_metadata = {
        "image_count": image_count,
        "text_count": text_count,
        "class_count": class_count,
        "prompt_policy": "synthetic-test",
        "prompt_name": None,
        "template_hash": "c" * 64,
        "classnames_hash": "d" * 64 if class_count is not None else None,
        "image_id_order_hash": image_id_order_hash,
        "text_id_order_hash": "e" * 64,
        "positive_pair_count": text_count if dataset.task == "retrieval" else None,
        "batch_size_actual": 2,
        "image_batch_size_actual": 2,
        "text_batch_size_actual": 2,
        "oom_history": [],
    }
    if retrieval_variant is not None:
        image_ids = [f"image-{index}" for index in range(image_count)]
        text_ids = (
            [f"{image_id}#0" for image_id in image_ids]
            if retrieval_variant == "official_first_caption"
            else [
                f"image-{index % image_count}#{index // image_count}"
                for index in range(text_count)
            ]
        )
        evaluation_metadata.update(
            {
                "retrieval_variant": retrieval_variant,
                "retrieval_variant_reference_commit": (
                    "ee14a9a8a9bcde09d51f4a4b1dff5a75182a3596"
                    if retrieval_variant == "official_first_caption"
                    else None
                ),
                "caption_selection": (
                    "captions[0]"
                    if retrieval_variant == "official_first_caption"
                    else "all captions"
                ),
                "one_caption_per_image": (
                    True if retrieval_variant == "official_first_caption" else None
                ),
                "candidate_counts": {"images": image_count, "texts": text_count},
                "image_ids": image_ids,
                "text_ids": text_ids,
                "image_id_order_hash": "a" * 64,
                "text_id_order_hash": "b" * 64,
                "text_content_sha256": "c" * 64,
            }
        )
    if evaluation_metadata_overrides is not None:
        evaluation_metadata.update(evaluation_metadata_overrides)
    model_metadata = {
        "adapter_name": (
            "openclip_gemma" if embedding_dimension is not None else model.adapter
        ),
        "implementation_version": (
            "0.4.0" if embedding_dimension is not None else "test"
        ),
        "checkpoint_sha256": "1" * 64,
        "checkpoint_files": [],
        "embedding_dimension_strategy": None,
        "native_embedding_dimension": None,
        "embedding_generation_mode": None,
        "preprocessing_config": {
            "embedding_dimension_strategy": (
                EMBEDDING_DIMENSION_STRATEGY if embedding_dimension is not None else None
            ),
            "native_embedding_dimension": (
                NATIVE_EMBEDDING_DIMENSION if embedding_dimension is not None else None
            ),
            "embedding_generation_mode": (
                "native_truncate_dim" if embedding_dimension is not None else None
            ),
        },
        "parameter_count": 123_456_789,
        "model_download_seconds": 1.0,
        "tokenizer_repository": model.tokenizer_repository or f"open_clip:{model.model_id}",
        "tokenizer_revision": model.tokenizer_revision,
        "tokenizer_license": model.tokenizer_license,
    }
    if model_metadata_overrides is not None:
        model_metadata.update(model_metadata_overrides)
    return _make_result(
        model_key=model_key,
        dataset_key=dataset_key,
        protocol=protocol,
        language=language,
        precision="fp32",
        requested_device="cpu",
        actual_device="cpu",
        batch_size=2,
        seed=0,
        embedding_dimension=embedding_dimension,
        status=status,
        reason=reason,
        source_commit_sha="a" * 40,
        lock_sha256="f" * 64,
        dirty=False,
        hardware={
            "gpu_name": None,
            "gpu_vram_bytes": None,
            "driver_version": None,
            "torch_version": None,
            "torch_cuda_version": None,
        },
        configuration_hash=f"configuration-{selected_run_id}",
        run_id=selected_run_id,
        data_terms_confirmed=selected_terms_confirmation,
        retrieval_variant=retrieval_variant,
        dataset_record=dataset_record,
        model_metadata=model_metadata,
        evaluation_metadata=evaluation_metadata,
        metrics=metrics,
        timings={
            "throughput_images_per_sec": 12.5,
            "throughput_texts_per_sec": 24.5,
            "inference_ms_median": 5.0,
            "inference_ms_iqr": 1.0,
            "image_inference_ms_median": 4.0,
            "text_inference_ms_median": 6.0,
            "gpu_peak_allocated_bytes": None,
            "gpu_peak_reserved_bytes": None,
        },
    )
